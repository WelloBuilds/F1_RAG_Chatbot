# # Milestone 3 — Member 1: Intent classification & entity extraction
#
# **What this notebook does (sections 1.a and 1.b of the brief)**
#
# 1. Builds name lists (gazetteers) from the Milestone 1 Kaggle CSVs.
# 2. Extracts entities from a message: drivers, constructors, circuits, races (Grand Prix + year), seasons / year ranges. Ambiguous or missing entities produce a clarifying question.
# 3. Classifies the intent with **two approaches**: rule-based and embedding similarity (plus a hybrid).
# 4. Evaluates both on one labelled set (accuracy + confusion matrix) and shows entity-extraction failures and fixes.
#
# **What it does NOT do:** the session cache and follow-up handling belong to Member 4. This notebook only returns what Member 4 needs (`analyze()` below, with `followup_candidate` and `pronoun` flags and a reusable `check_required()`).
#
# **Run order:** top to bottom. The cells before "EVALUATION" are the reusable module (they are also exported as `nlu.py` for the team repo).
#
# **Things to agree with Member 2 before you trust the results:** the intent names and the required slots of each intent (cell "Intents and required slots"). Change them there and everything else follows.

# pip install sentence-transformers rapidfuzz seaborn scikit-learn pandas

import os, re, unicodedata, json, time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz

# ## 0. Load the data
# Set the environment variable `F1_DATA` to a folder holding the CSVs, or let it use `kagglehub` (same as Milestone 1).

def locate_data():
    env = os.environ.get("F1_DATA")
    if env and (Path(env) / "drivers.csv").exists():
        return Path(env)
    try:
        import kagglehub
        return Path(kagglehub.dataset_download("rohanrao/formula-1-world-championship-1950-2020"))
    except Exception:
        for p in ["/kaggle/input/formula-1-world-championship-1950-2020",
                  "/kaggle/input/datasets/rohanrao/formula-1-world-championship-1950-2020", "./data", "."]:
            if (Path(p) / "drivers.csv").exists():
                return Path(p)
    raise FileNotFoundError("Put the Milestone 1 CSVs in a folder and set F1_DATA to it.")

DATA = locate_data()
drivers = pd.read_csv(DATA / "drivers.csv")
constructors = pd.read_csv(DATA / "constructors.csv")
circuits = pd.read_csv(DATA / "circuits.csv")
races = pd.read_csv(DATA / "races.csv")
results = pd.read_csv(DATA / "results.csv", usecols=["raceId", "driverId", "constructorId"])
FIRST_YEAR, LAST_YEAR = int(races["year"].min()), int(races["year"].max())

# ## 1. Intents and required slots
# Integration note: qualifying_grid accepts race/circuit/driver because its own seed set includes season-level driver pole/Q3 questions.
# 10 labels = 8 in-domain intents (the 7 rows of the brief's table, with "driver at a circuit" added as the extra one) + `out_of_scope` + `podium_prediction`.
#
# `required`: `all` = every slot must be filled, `any` = at least one. Slots: `driver`, `driver2`, `constructor`, `circuit`, `race`, `year`, `year_range`.
# **Agree these with Member 2** (their Cypher templates decide what is really required).

INTENTS = {
    "driver_performance":      {"all": ["driver"], "any": [],
                                "desc": "Season points/wins, career podiums, average finish of one driver"},
    "driver_circuit_record":   {"all": ["driver", "circuit"], "any": [],
                                "desc": "A driver's wins/podiums/results at one circuit"},
    "constructor_performance": {"all": ["constructor"], "any": [],
                                "desc": "Constructor points, wins, reliability over a period"},
    "head_to_head":            {"all": ["driver", "driver2"], "any": [],
                                "desc": "Two drivers compared (teammates, who finished ahead)"},
    "race_circuit_facts":      {"all": [], "any": ["race", "circuit"],
                                "desc": "Race winner/podium, races held at a circuit, circuit location"},
    "qualifying_grid":         {"all": [], "any": ["race", "circuit", "driver"],
                                "desc": "Pole positions, grid vs finish gains, Q3 appearances"},
    "pit_stops":               {"all": ["race"], "any": [],
                                "desc": "Fastest pit stop, stops per driver in a race"},
    "season_history":          {"all": [], "any": ["year", "year_range"],
                                "desc": "Champions, drivers per season, team changes between seasons"},
    "podium_prediction":       {"all": ["driver"], "any": [],
                                "desc": "Run the podium model for a driver (goes to the prediction view)"},
}
IN_DOMAIN = [i for i in INTENTS if i != "podium_prediction"]
ALL_LABELS = list(INTENTS) + ["out_of_scope"]          # 10 labels
PRED_LABELS = ALL_LABELS + ["rephrase"]                 # what a classifier may output

# ## 2. Text normalisation and gazetteers
# Everything is compared in a normalised form: lower case, accents removed, punctuation dropped, spaces ignored. So "Pérez" = "perez", "redbull" = "Red Bull", "Monte-Carlo" = "montecarlo".

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

def compact(s):
    return norm(s).replace(" ", "")

# --- hand-made tables (these are the "limitations and fixes" you can talk about in the report) ---
CONSTRUCTOR_ALIASES = {      # alias -> constructorRef in constructors.csv
    "red bull racing": "red_bull", "redbull": "red_bull", "rbr": "red_bull",
    "mercedes amg": "mercedes", "mercedes benz": "mercedes", "merc": "mercedes",
    "scuderia ferrari": "ferrari", "mclaren racing": "mclaren", "williams racing": "williams",
    "alpine": "alpine", "alpine f1": "alpine", "haas": "haas", "aston": "aston_martin",
    "toro rosso": "toro_rosso", "alphatauri": "alphatauri", "alpha tauri": "alphatauri",
    "force india": "force_india", "racing point": "racing_point", "alfa romeo": "alfa",
}
# Team names that are also ordinary English words: never match them on their own.
STOP_TEAMS = {"march", "eagle", "shadow", "wolf", "lola", "alta"}
# Names shared by a famous driver and a small old team: read them as the DRIVER.
PREFER_DRIVER = {"prost", "stewart", "surtees"}
# Surnames that are everyday words: only accept them as a surname if typed with a capital letter.
COMMON_SURNAMES = {"may", "hill", "brown", "wilson", "taylor", "moss", "ward", "bell", "field", "lee",
                   "rose", "day", "gray", "long", "young", "white", "price", "king", "west", "walker"}
CIRCUIT_ALIASES = {          # alias -> circuitRef in circuits.csv
    "cota": "americas", "paul ricard": "ricard", "barcelona": "catalunya", "singapore": "marina_bay",
    "abu dhabi": "yas_marina", "yas marina": "yas_marina", "mexico city": "rodriguez",
    "montreal": "villeneuve", "melbourne": "albert_park", "bahrain": "bahrain", "sakhir": "bahrain",
}

# --- drivers ---
dname = {int(r.driverId): f"{r.forename} {r.surname}" for r in drivers.itertuples()}
d_full, d_sur = defaultdict(set), defaultdict(set)
for r in drivers.itertuples():
    d_full[compact(f"{r.forename} {r.surname}")].add(int(r.driverId))
    d_sur[compact(r.surname)].add(int(r.driverId))
_res = results.merge(races[["raceId", "year"]], on="raceId")
driver_years = {int(k): set(v) for k, v in _res.groupby("driverId")["year"].apply(set).items()}
driver_teams = {int(k): set(v) for k, v in _res.groupby("driverId")["constructorId"].apply(set).items()}
con_years = {int(k): set(v) for k, v in _res.groupby("constructorId")["year"].apply(set).items()}
driver_race_count = {int(k): int(v) for k, v in results.groupby("driverId").size().items()}

# --- constructors ---
cname = {int(r.constructorId): r.name for r in constructors.itertuples()}
ref2cid = {r.constructorRef: int(r.constructorId) for r in constructors.itertuples()}
c_lookup = defaultdict(set)
for r in constructors.itertuples():
    k = compact(r.name)
    if k and k not in STOP_TEAMS and k not in PREFER_DRIVER:
        c_lookup[k].add(int(r.constructorId))
_bad = [ref for ref in CONSTRUCTOR_ALIASES.values() if ref not in ref2cid]
for alias, ref in CONSTRUCTOR_ALIASES.items():
    if ref in ref2cid:
        c_lookup[compact(alias)].add(ref2cid[ref])
if _bad:
    print("WARNING: constructor aliases with an unknown constructorRef:", set(_bad))

# --- circuits (name, city and ref; country is skipped on purpose: "Italy" has several circuits) ---
cir_name = {int(r.circuitId): r.name for r in circuits.itertuples()}
ref2circ = {r.circuitRef: int(r.circuitId) for r in circuits.itertuples()}
cir_lookup = defaultdict(set)
for r in circuits.itertuples():
    for field in (r.name, r.location, str(r.circuitRef).replace("_", " ")):
        k = compact(field)
        if k and k not in d_sur:                   # "Villeneuve" must stay a driver surname
            cir_lookup[k].add(int(r.circuitId))
for alias, ref in CIRCUIT_ALIASES.items():
    if ref in ref2circ:
        cir_lookup[compact(alias)].add(ref2circ[ref])

# --- Grand Prix names: "German Grand Prix" -> stem "german" ---
races["gp"] = races["name"].map(norm).str.replace(r"\s*grand prix$", "", regex=True)
gp_lookup = {compact(s): s for s in races["gp"].unique()}
race_index = {(int(r.year), r.gp): int(r.raceId) for r in races.itertuples()}
race_circuit = {int(r.raceId): int(r.circuitId) for r in races.itertuples()}
# (circuit, year) -> raceId. Only resolved when exactly one race matches
# (Silverstone 2020 had two races, so it stays unresolved and Member 2 can ask).
circuit_year_races = defaultdict(list)
for r in races.itertuples():
    circuit_year_races[(int(r.circuitId), int(r.year))].append(int(r.raceId))

def resolve_race(circuit_id, year):
    ids = circuit_year_races.get((circuit_id, year), [])
    return ids[0] if len(ids) == 1 else None
GP_FALLBACK = {"brazilian": "sao paulo", "sao paulo": "brazilian", "mexican": "mexico city", "mexico city": "mexican"}

clash = sorted(set(d_sur) & set(c_lookup))

# ## 3. Years, seasons and ranges
# Convention (tell Member 2): ranges are **inclusive** `{start, end}`. "before 2020" gives `end = 2019`; "after 2015" gives `start = 2016`; "since 2018" gives `start = 2018`.

Y = r"(19[5-9]\d|20[0-2]\d)"

def parse_years(text):
    t = text.lower()
    rng = None
    m = re.search(rf"\b(?:between|from)\s+{Y}\s*(?:and|to|until|through|-|–|—)\s*{Y}\b", t) \
        or re.search(rf"\b{Y}\s*[-–—]\s*{Y}\b", t)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        rng = {"start": min(a, b), "end": max(a, b)}
    elif (m := re.search(rf"\b(?:before|prior to|earlier than)\s+{Y}\b", t)):
        rng = {"start": FIRST_YEAR, "end": int(m.group(1)) - 1}
    elif (m := re.search(rf"\bafter\s+{Y}\b", t)):
        rng = {"start": int(m.group(1)) + 1, "end": LAST_YEAR}
    elif (m := re.search(rf"\b(?:since|from)\s+{Y}\b", t)):
        rng = {"start": int(m.group(1)), "end": LAST_YEAR}
    years = []
    for y in re.findall(rf"\b{Y}\b", t):
        if int(y) not in years:
            years.append(int(y))
    year = years[0] if (years and not rng) else None
    return year, rng, years

def parse_prediction_fields(text):
    """Pre-race numbers a user may give in a prediction message (extend with Member 4's model features)."""
    t = text.lower()
    out = {}
    if re.search(r"\b(from|on|start\w*|qualif\w*)\s+(the\s+)?pole\b", t):
        out["grid"] = 1
    m = re.search(r"\b(?:grid(?: position)?|start(?:ing|s|ed)?(?: from| in| on)?|qualif\w*(?: in| on)?|from)"
                  r"\s*(?:p|position\s*|pos\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if m:
        out["grid"] = int(m.group(1))
    return out

# ## 4. Entity extractor
# Order matters: full driver names -> Grand Prix names -> constructors -> circuits -> driver surnames -> typos.
# Each match removes its words, so "Monaco Grand Prix" is one race (not a race and a circuit) and "Williams" is a team, not a driver.

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
COMMON_WORDS = {"podiums", "points", "winners", "drivers", "finished", "finishing", "between", "qualifying",
                "position", "positions", "season", "seasons", "championship", "constructors", "circuit",
                "average", "starting", "fastest", "reliable", "teammates", "compare", "strategy", "results",
                "record", "races", "career", "predict", "prediction", "probability", "podium", "weather",
                "victories", "retirements", "standings", "appearances", "champion", "grand", "prix"}

def tokenize(text):
    toks, caps = [], []
    for raw in TOKEN_RE.findall(text):
        n = norm(raw)
        if n and n != "s":                      # drop empty tokens and the possessive "s"
            toks.append(n)
            caps.append(raw[0].isupper())
    return toks, caps

def match_spans(toks, used, lookup, maxn=5, accept=None):
    hits = []
    for n in range(maxn, 0, -1):
        for i in range(len(toks) - n + 1):
            if any(j in used for j in range(i, i + n)):
                continue
            key = "".join(toks[i:i + n])
            if key in lookup and (accept is None or accept(i, n, key)):
                hits.append((i, i + n, lookup[key]))
                used.update(range(i, i + n))
    return sorted(hits, key=lambda h: h[0])

def find_gp(toks, used):
    for n in range(4, 0, -1):
        for i in range(len(toks) - n + 1):
            if any(j in used for j in range(i, i + n)):
                continue
            key = "".join(toks[i:i + n])
            if key in gp_lookup:
                j = i + n
                if toks[j:j + 2] == ["grand", "prix"]:
                    end = j + 2
                elif toks[j:j + 1] == ["gp"]:
                    end = j + 1
                else:
                    continue
                used.update(range(i, end))
                return gp_lookup[key], i, end
    return None

def narrow(ids, years, team_ids, id_years, id_teams, id_races=None):
    """Use the year(s) and the team in the message to pick between people/teams that share a name."""
    keep = sorted(ids)
    if len(keep) == 1:
        return keep
    if years:
        k = [d for d in keep if id_years.get(d, set()) & years]
        keep = k or keep
    if team_ids and id_teams:
        k = [d for d in keep if id_teams.get(d, set()) & team_ids]
        keep = k or keep
    if len(keep) > 1 and id_races:                      # dominance tie-break
        counts = sorted(((id_races.get(d, 0), d) for d in keep), reverse=True)
        if counts[0][0] >= 5 * max(counts[1][0], 1):    # one driver has 5x more races
            return [counts[0][1]]
    return keep

PRONOUN_RE = re.compile(r"\b(he|his|him|she|her|hers)\b")

@lru_cache(maxsize=8192)
def extract_entities(text):
    toks, caps = tokenize(text)
    used, labels = set(), {}
    d_hits, c_hits, k_hits = [], [], []

    for s, e, ids in match_spans(toks, used, d_full):                      # 1 full driver names
        d_hits.append((s, set(ids), False)); labels[(s, e)] = "[driver]"
    gp = find_gp(toks, used)                                                # 2 Grand Prix
    if gp:
        labels[(gp[1], gp[2])] = "[race]"
    for s, e, ids in match_spans(toks, used, c_lookup):                    # 3 constructors
        c_hits.append((s, set(ids))); labels[(s, e)] = "[team]"
    for s, e, ids in match_spans(toks, used, cir_lookup):                  # 4 circuits
        k_hits.append((s, set(ids))); labels[(s, e)] = "[circuit]"
    accept = lambda i, n, key: not (key in COMMON_SURNAMES and not caps[i])
    for s, e, ids in match_spans(toks, used, d_sur, accept=accept):        # 5 driver surnames
        d_hits.append((s, set(ids), False)); labels[(s, e)] = "[driver]"
    sur_list = [k for k in d_sur if len(k) >= 6]                           # 6 typos
    for i, tok in enumerate(toks):
        if i in used or len(tok) < 6 or tok.isdigit() or tok in COMMON_WORDS:
            continue
        best = process.extractOne(tok, sur_list, scorer=fuzz.ratio, score_cutoff=90)
        if best:
            d_hits.append((i, set(d_sur[best[0]]), True)); used.add(i); labels[(i, i + 1)] = "[driver]"

    year, year_range, years = parse_years(text)
    if year_range:
        yset = set(range(year_range["start"], year_range["end"] + 1))
    else:
        yset = set(years)

    race = None
    if gp:
        ry = years[0] if years else None
        rid = (race_index.get((ry, gp[0])) or race_index.get((ry, GP_FALLBACK.get(gp[0], "")))) if ry else None
        race = {"gp": gp[0], "year": ry, "raceId": rid,
                "status": "found" if rid else ("no_year" if ry is None else "no_such_race")}

    con_list, amb = [], []
    team_ids = set()
    for s, ids in sorted(c_hits, key=lambda h: h[0]):
        ids2 = narrow(ids, yset, None, con_years, None)
        if len(ids2) == 1:
            if ids2[0] not in [c["id"] for c in con_list]:
                con_list.append({"id": ids2[0], "name": cname[ids2[0]]}); team_ids.add(ids2[0])
        else:
            amb.append({"slot": "constructor", "label": "team",
                        "options": [{"id": i, "name": cname[i]} for i in ids2]})
    cir_list = []
    for s, ids in sorted(k_hits, key=lambda h: h[0]):
        ids = sorted(ids)
        if len(ids) == 1:
            if ids[0] not in [c["id"] for c in cir_list]:
                cir_list.append({"id": ids[0], "name": cir_name[ids[0]]})
        else:
            amb.append({"slot": "circuit", "label": "circuit",
                        "options": [{"id": i, "name": cir_name[i]} for i in ids]})
    drv_list, seen = [], set()
    for s, ids, fuzzy in sorted(d_hits, key=lambda h: h[0]):
        ids2 = narrow(ids, yset, team_ids, driver_years, driver_teams,driver_race_count)
        key = tuple(ids2)
        if key in seen:
            continue
        seen.add(key)
        if len(ids2) == 1:
            drv_list.append({"id": ids2[0], "name": dname[ids2[0]], "fuzzy": fuzzy})
        else:
            sur = {dname[i].split()[-1] for i in ids2}
            amb.append({"slot": "driver", "label": sur.pop() if len(sur) == 1 else "driver",
                        "options": [{"id": i, "name": dname[i]} for i in ids2]})

    masked_toks = []
    skip = set()
    for (s, e), lab in sorted(labels.items()):
        skip.update(range(s, e))
    for i, t in enumerate(toks):
        if re.fullmatch(Y, t) and i not in skip:
            masked_toks.append("[year]")
        elif i in skip:
            lab = next((l for (s, e), l in labels.items() if s == i), None)
            if lab:
                masked_toks.append(lab)
        else:
            masked_toks.append(t)

    norm_text = " ".join(toks)
    return {
        "text": text, "norm": norm_text, "masked": " ".join(masked_toks),
        "drivers": drv_list, "constructors": con_list, "circuits": cir_list,
        "ambiguous": amb, "race": race, "year": year, "year_range": year_range, "years": years,
        "pronoun": bool(PRONOUN_RE.search(text.lower())),
        "prediction_fields": parse_prediction_fields(text),
    }


# ## 5. Slots, required-slot check and clarification questions
# `to_slots` flattens the entities into what the Cypher templates need. `check_required` returns a clarifying question when something is missing or ambiguous. **Member 4 calls `check_required` again after merging the cache**, so "What about Norris?" or "How many points did he score in 2019?" get their missing slots from the session.

def to_slots(ent):
    s = {"driver": None, "driver2": None, "constructor": None, "circuit": None,
         "race": None, "year": ent["year"], "year_range": ent["year_range"]}
    for k, d in zip(("driver", "driver2"), ent["drivers"][:2]):
        s[k] = d["id"]
    if ent["constructors"]:
        s["constructor"] = ent["constructors"][0]["id"]
    if ent["circuits"]:
        s["circuit"] = ent["circuits"][0]["id"]
    if ent["race"] and ent["race"]["status"] == "found":
        s["race"] = ent["race"]["raceId"]
        if not s["circuit"]:                                   # NEW: "Miami Grand Prix" -> Miami circuit
            s["circuit"] = race_circuit[s["race"]]
    elif s["circuit"] and s["year"]:                           # NEW: "Monza in 2021" -> the 2021 Monza race
        s["race"] = resolve_race(s["circuit"], s["year"])
    return s
    

def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

def ambiguity_question(amb):
    opts = [o["name"] for o in amb["options"]][:6]
    if amb["slot"] == "driver" and amb["label"] != "driver":
        opts = [n.rsplit(" ", 1)[0] for n in opts]          # "Michael, Ralf or Mick"
    return f"Which {amb['label']} do you mean: {_join(opts)}?"

MISSING_Q = {"driver": "Which driver do you mean?", "driver2": "Which second driver should I compare with?",
             "constructor": "Which team do you mean?", "circuit": "Which circuit do you mean?",
             "race": "Which race (Grand Prix and year) do you mean?", "year": "Which season do you mean?"}

def check_required(intent, slots, ent=None):
    """Returns None if all required slots are filled, else a clarifying question (string)."""
    req = INTENTS.get(intent)
    if not req:
        return None
    ent = ent or {"ambiguous": [], "race": None}
    need_slots = set(req["all"]) | set(req["any"])
    if ent["ambiguous"]:                                     # an ambiguous name is always asked first
        return ambiguity_question(ent["ambiguous"][0])
    race = ent.get("race")
    if race and "race" in need_slots and not slots.get("race"):
        if race["status"] == "no_such_race":
            return f"I could not find a {race['year']} {race['gp'].title()} Grand Prix. Which race do you mean?"
        if race["status"] == "no_year":
            return f"Which year's {race['gp'].title()} Grand Prix do you mean?"
    for k in req["all"]:
        if not slots.get(k):
            return MISSING_Q[k]
    if req["any"] and not any(slots.get(k) for k in req["any"]):
        choices = set(req["any"])
        if choices == {"race", "circuit"}:
            return "Which race or circuit do you mean?"
        if choices == {"race", "circuit", "driver"}:
            return "Which driver, race or circuit do you mean?"
        return "Which season do you mean? (a year or a range of years)"
    return None

# ## 6. Out-of-scope gate (symbolic, never by similarity)
# A message is out of scope when it matches a pattern for something the graph cannot answer or something that is not F1, **or** when it contains no F1 entity, no year, no pronoun and no F1 vocabulary. Align `OOS_PATTERNS` with what Member 2's graph really lacks.

OOS_PATTERNS = [
    r"\b(tyres?|tires?|compounds?)\b", r"\b(weather|rain|temperature|wind)\b",
    r"\b(salary|salaries|earn|earns|net worth|paid|contract|sponsor\w*)\b",
    r"\b(engines?|horsepower|power unit|gearbox|aerodynamic\w*|fuel)\b",
    r"\b(dating|girlfriend|boyfriend|wife|husband|married|kids|children)\b",
    r"\b(best|greatest|goat)\b.*\b(of all time|ever)\b", r"\bgoat\b",
    r"\b(poem|joke|recipe|song|story|essay|translate|write me)\b",
    r"\b(nba|nfl|nhl|mlb|football|soccer|tennis|cricket|golf|rugby|olympic\w*|premier league|world cup|basketball)\b",
    r"\bcapital of\b", r"\b(president|election|bitcoin|stock market|movie|film)\b",
    r"\b(penalty|penalties|safety car|team radio|red flag)\b",
]
F1_STRONG = (r"\b(f1|formula|grand prix|gp|drivers?|races?|racing|qualif\w*|pole|grid|pit|pits|laps?|podiums?|"
             r"championship|champion\w*|constructors?|circuit|season|seasons|team|teams|standings?|dnfs?)\b")

def gate(ent):
    """Returns 'out_of_scope' or None (None = continue to the intent classifiers)."""
    t = ent["norm"]
    if any(re.search(p, t) for p in OOS_PATTERNS):
        return "out_of_scope"
    has_entity = ent["drivers"] or ent["constructors"] or ent["circuits"] or ent["ambiguous"] or ent["race"]
    if has_entity or ent["years"] or ent["pronoun"] or re.search(F1_STRONG, t):
        return None
    return "out_of_scope"

# ## 7. Approach A — rule-based classifier
# Keyword/regex patterns with weights (including paraphrase patterns such as "finished ahead of", "in front of", "how often did X beat Y"), plus entity cues (two drivers -> head-to-head; driver + circuit -> driver at a circuit). Highest score wins; if the best score is not above 0 the answer is `rephrase`.

RULES = {
    "podium_prediction": [
        (r"\bpredict\w*", 4),
        (r"\b(will|would|going to|likely to)\b.*\b(podium|top three|top 3)\b", 6),
        (r"\b(chance|chances|probability|likelihood|odds)\b.*\b(podium|top three|top 3)\b", 4),
        (r"\bpodium (forecast|prediction|probability|chance|chances)\b", 4),
        (r"\b(forecast|predicted)\b", 2)],
    "driver_performance": [
        (r"\bhow many (points|podiums?|wins|races|championships|titles|fastest laps?|dnfs?|retirements?|starts)\b", 2),
        (r"\b(points|podiums?|wins|victories|dnfs?|fastest laps?|titles)\b", 1),
        (r"\b(career|total|overall)\b", 1),
        (r"\b(average|avg|mean) (finish|finishing|position|result)\b", 2),
        (r"\b(races? started|starts)\b", 1)],
    "driver_circuit_record": [
        (r"\b(record|best result|best finish|results?|performance|perform\w*|ever win|ever won)\b", 1)],
    "constructor_performance": [
        (r"\breliab\w*", 3),
        (r"\b(retirements?|dnf rate|dnfs|breakdowns?|failures?|fail to finish|failed to finish|mechanical)\b", 2),
        (r"\bconstructors? (points|championship|standings?|title)\b", 3),
        (r"\bteam (points|wins|podiums)\b", 2)],
    "head_to_head": [
        (r"\b(ahead|beat|beaten|beating|outqualif\w*|outperform\w*|teammates?|team mates?|head to head|h2h|"
         r"versus|vs|against|compare\w*|comparison|quicker|faster|stronger)\b", 2),
        (r"\bfinish\w* (ahead|in front|higher)\b", 3),
        (r"\bin front\b", 3)],
    "race_circuit_facts": [
        (r"\bwho won\b", 2),
        (r"\b(winner|winners|won the|took the win|take the win|victory)\b", 2),
        (r"\b(top three|top 3|podium)\b", 1),
        (r"\b(where|location|located|city|country|hosted|host|held|take place|taken place|first race|last race)\b", 2),
        (r"\bwhich (races|grands prix)\b", 2),
        (r"\bhow many (races|grands prix)\b", 2)],
    "qualifying_grid": [
        (r"\b(pole|poles|pole position|pole positions)\b", 3),
        (r"\b(grid|starting grid|starting position|starting positions|qualif\w*)\b", 2),
        (r"\bq[123]\b", 3),
        (r"\bstarted (on|from)\b", 1),
        (r"\b(gained|lost|made up|climb\w*)\b.*\b(places|positions)\b", 3),
        (r"\bclimb\w*", 2), (r"\b(places|positions)\b", 1),
        (r"\bfrom the (grid|back)\b", 3)],
    "pit_stops": [
        (r"\b(pit|pits|pitted|pitting|pit lane)\b", 4),
        (r"\b(stops?|stopped)\b", 2),
        (r"\b(stops per|number of stops|how many stops)\b", 3),
        (r"\b(slowest|quickest|fastest) stop\b", 4),
        (r"\bstrateg\w*", 2)],
    "season_history": [
        (r"\b(changed|switched|moved|left|joined|transferred|swapped|move)\b.*\b(teams?|constructors?)\b", 4),
        (r"\b(teams?|constructors?)\b.*\b(changed|switched|moved|left|joined|transferred)\b", 3),
        (r"\b(entered|took part|participated|competed|raced|competing|taking part)\b", 2),
        (r"\bchampion\w*", 3),
        (r"\b(standings?|leader|led the|top of the)\b", 3),
        (r"\bseason\b", 1)],
}
PRIORITY = ["podium_prediction", "pit_stops", "head_to_head", "qualifying_grid", "driver_circuit_record",
            "race_circuit_facts", "constructor_performance", "season_history", "driver_performance"]

def rule_scores(ent):
    t = ent["norm"]
    sc = {i: 0.0 for i in INTENTS}
    for intent, pats in RULES.items():
        for pat, w in pats:
            if re.search(pat, t):
                sc[intent] += w
    nd = len(ent["drivers"]) + sum(a["slot"] == "driver" for a in ent["ambiguous"])
    has_driver = nd > 0 or ent["pronoun"]
    has_con = bool(ent["constructors"]) or any(a["slot"] == "constructor" for a in ent["ambiguous"])
    has_cir = bool(ent["circuits"]) or any(a["slot"] == "circuit" for a in ent["ambiguous"])
    has_race = bool(ent["race"])
    has_year = bool(ent["years"])
    if not has_driver:
        sc["driver_performance"] -= 3
        sc["driver_circuit_record"] -= 3
    if nd >= 2:
        sc["head_to_head"] += 4
    if has_driver and has_cir:
        sc["driver_circuit_record"] += 4
    if has_driver and not has_cir and not has_race:
        sc["driver_performance"] += 1
    if has_con and not has_driver:
        sc["constructor_performance"] += 3
    if has_cir and not has_driver:
        sc["race_circuit_facts"] += 2
    if has_race:
        sc["race_circuit_facts"] += 2
    if has_year and not (has_driver or has_con or has_cir or has_race):
        sc["season_history"] += 2
    return sc

def keyword_score(ent):
    """Best total of the keyword/regex weights alone (no entity cues). 0 means the message names no intent."""
    t = ent["norm"]
    return max(sum(w for pat, w in pats if re.search(pat, t)) for pats in RULES.values())

def is_followup(ent, rule_score):
    """A short message that names entities but no intent ('And in 2020?', 'What about Norris?', '2021?')."""
    has_any = ent["drivers"] or ent["constructors"] or ent["circuits"] or ent["ambiguous"] \
        or ent["race"] or ent["years"]
    if not has_any or keyword_score(ent) > 0 or rule_score >= 3:
        return False
    return len(ent["norm"].split()) <= 6 or bool(re.match(r"^(and|what about|how about|also|then|same for)\b", ent["norm"]))

def classify_rule(ent):
    sc = rule_scores(ent)
    best = max(PRIORITY, key=lambda i: (sc[i], -PRIORITY.index(i)))
    ordered = sorted(sc.values(), reverse=True)
    if sc[best] <= 0:
        return "rephrase", {"score": sc[best], "margin": 0.0, "scores": sc}
    return best, {"score": sc[best], "margin": ordered[0] - ordered[1], "scores": sc}

# ## 8. Approach B — embedding similarity
# 5 example phrasings per intent are embedded **once** (with the entities masked as `[driver]`, `[circuit]`, ... so the model compares the *shape* of the question, not the names). A message gets the intent of its most similar example (cosine). If the best score is below `MIN_SCORE`, or less than `MARGIN` above the second-best intent, the answer is `rephrase`. **There is no `out_of_scope` example set: out-of-scope comes from the gate above, never from similarity.**
#
# Model: `all-MiniLM-L6-v2` (small, runs locally and for free, strong on short English sentences).

SEEDS = {
    "driver_performance": [
        "How many podiums did Leclerc get in 2022?", "How many points did Verstappen score in 2021?",
        "What is Fernando Alonso's career number of wins?", "What was Vettel's average finishing position in 2013?",
        "How many wins does Button have?"],
    "driver_circuit_record": [
        "How many wins did Hamilton have at Silverstone before 2020?", "What is Verstappen's record at Spa?",
        "How many times did Alonso finish on the podium at Monza?",
        "What is Vettel's average finishing position at Suzuka?", "How did Leclerc perform at Baku?"],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?", "How many constructor points did Ferrari score in 2019?",
        "What is McLaren's DNF rate in 2015?", "How many races did Red Bull win in 2022?",
        "How did Mercedes do in the constructors championship in 2016?"],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Compare Hamilton and Rosberg as teammates at Mercedes.",
        "Did Vettel beat Webber more often in qualifying?",
        "Who was the stronger teammate, Leclerc or Sainz?",
        "How many times did Alonso beat Massa when they were teammates?"],
    "race_circuit_facts": [
        "Who won the 2019 German Grand Prix?", "Who was on the podium at the 2021 Italian Grand Prix?",
        "Which races were held at Monza?", "Where is the Suzuka circuit located?",
        "Which country is Silverstone in?"],
    "qualifying_grid": [
        "Which driver gained the most places from the grid at Monza in 2021?",
        "Who took pole position at the 2018 Hungarian Grand Prix?",
        "How many pole positions did Hamilton take in 2015?", "How many times did Leclerc reach Q3 in 2022?",
        "Who lost the most positions from the starting grid at the 2019 Brazilian Grand Prix?"],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
        "How many pit stops did Verstappen make at the 2022 Dutch Grand Prix?",
        "What was the average number of stops per driver at the 2021 Spanish Grand Prix?",
        "Which driver had the quickest stop in the 2019 German Grand Prix?",
        "How long was the slowest pit stop at the 2020 Bahrain Grand Prix?"],
    "season_history": [
        "Which drivers changed teams between 2020 and 2021?", "Who led the championship in 2016?",
        "Which drivers raced in the 2018 season?", "Who won the drivers championship in 2012?",
        "Which teams took part in the 2010 season?"],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Verstappen finish on the podium at Monza?",
        "What is Russell's podium probability starting from P4 at the Hungarian Grand Prix?",
        "Can you predict whether Sainz will podium in Baku?",
        "Is Piastri likely to get a podium at the 2024 Dutch Grand Prix?"],
}
MIN_SCORE, MARGIN = 0.50, 0.03          # tuned on a dev split in the evaluation section
_embedder = {}

def get_embedder(name="sentence-transformers/all-MiniLM-L6-v2"):
    if "m" not in _embedder:
        from sentence_transformers import SentenceTransformer
        _embedder["m"] = SentenceTransformer(name)
    return _embedder["m"]

def encode(texts):
    return get_embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)

_seed_cache = {}
def seed_matrix():
    if not _seed_cache:
        for intent, phrases in SEEDS.items():
            masked = [extract_entities(p)["masked"] for p in phrases]
            _seed_cache[intent] = encode(masked)
    return _seed_cache

@lru_cache(maxsize=8192)
def embed_scores(masked_text):
    q = encode([masked_text])[0]
    return {intent: float(np.max(mat @ q)) for intent, mat in seed_matrix().items()}

def decide_embed(scores, min_score=None, margin=None):
    min_score = MIN_SCORE if min_score is None else min_score
    margin = MARGIN if margin is None else margin
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, s1), (_, s2) = ranked[0], ranked[1]
    if s1 < min_score or (s1 - s2) < margin:
        return "rephrase", {"score": s1, "margin": s1 - s2, "scores": scores}
    return best, {"score": s1, "margin": s1 - s2, "scores": scores}

def classify_embed(ent):
    return decide_embed(embed_scores(ent["masked"]))

# ## 9. Hybrid, and the single entry point `analyze()`
# Hybrid = trust the rules when they are confident (score >= 2 and a lead of >= 1 over the runner-up), otherwise ask the embedding model.

RULE_CONF, RULE_LEAD = 2, 1

def classify(text, kind="hybrid"):
    """kind: 'rule' | 'embed' | 'hybrid'. Returns (label, info). Labels include 'out_of_scope' and 'rephrase'."""
    ent = extract_entities(text)
    if gate(ent) == "out_of_scope":
        return "out_of_scope", {}
    if kind == "rule":
        return classify_rule(ent)
    if kind == "embed":
        return classify_embed(ent)
    label, info = classify_rule(ent)
    if label != "rephrase" and info["score"] >= RULE_CONF and info["margin"] >= RULE_LEAD:
        return label, {**info, "by": "rule"}
    label2, info2 = classify_embed(ent)
    return label2, {**info2, "by": "embed"}

OOS_MESSAGE = ("I don't have the knowledge to answer that. I can answer questions about Formula 1 drivers, "
               "teams, circuits, races, qualifying, pit stops and seasons that are in my knowledge graph.")
REPHRASE_MESSAGE = "I'm not sure what you are asking. Could you rephrase it, for example by naming a driver, team, race or season?"

def analyze(text, classifier="hybrid"):
    """One call for Member 4. Returns a dict: status, intent, entities, slots, message, flags."""
    ent = extract_entities(text)
    intent, info = classify(text, classifier)
    slots = to_slots(ent)
    out = {"text": text, "intent": intent, "status": None, "message": None, "slots": slots,
           "entities": ent, "info": {k: v for k, v in info.items() if k != "scores"},
           "pronoun": ent["pronoun"], "followup_candidate": False, "prediction_fields": {}}
    if intent == "out_of_scope":
        out.update(status="out_of_scope", message=OOS_MESSAGE)
    elif intent == "rephrase" and not is_followup(ent, classify_rule(ent)[1]["score"]):
        has_any = ent["drivers"] or ent["constructors"] or ent["circuits"] or ent["ambiguous"] \
            or ent["race"] or ent["years"]
        out.update(status="rephrase", message=REPHRASE_MESSAGE,
                   followup_candidate=bool(has_any and len(ent["norm"].split()) <= 8))
    elif is_followup(ent, classify_rule(ent)[1]["score"]):
        out.update(status="followup", intent=None, followup_candidate=True, message=None)
    else:
        q = check_required(intent, slots, ent)
        if intent == "podium_prediction":
            out["prediction_fields"] = {
                **ent["prediction_fields"],            # grid, plus anything you add to parse_prediction_fields
                "driver_id": slots["driver"],
                "race_id": slots["race"],
                "circuit_id": slots["circuit"],
                "constructor_id": slots["constructor"],
                "year": slots["year"],
            }
        if q:
            out.update(status="clarify", message=q)
        else:
            out.update(status="predict" if intent == "podium_prediction" else "ok")
    return out
