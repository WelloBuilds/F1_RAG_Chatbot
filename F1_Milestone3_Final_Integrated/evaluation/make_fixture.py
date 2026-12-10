"""Writes data/items_fixture.jsonl: a DRY-RUN set of evaluation items (47 items: 32 question-answering over 8 intents, 6 empty-result,
4 out-of-scope, 5 explanation) so the whole evaluation can be tested end to end without Neo4j or API keys.
EVERYTHING in it is invented (fictional drivers, teams and circuits, made-up numbers) and every item has fixture=true.
Never report results measured on it. For the real evaluation build the items from Member 2's pipeline with
items.build_items_from_pipeline(...). Run:  python -m evaluation.make_fixture"""
from pathlib import Path

from .items import EvalItem, save_items

OUT = Path(__file__).resolve().parent / "data" / "items_fixture.jsonl"
G = "Grand Prix results only (sprint races are not included)."


def qa(id_, intent, template, question, entities, rows):
    return EvalItem(id=id_, kind="qa", intent=intent, question=question, template=template, entities=entities, rows=rows, scope_note=G, fixture=True)


def items():
    out = [
        # ---- driver_performance
        qa("dp1", "driver_performance", "driver_season_stats", "How many points and wins did Marco Bellini have in 2015?", {"driver": "Marco Bellini", "season": 2015},
           [{"Driver": "Marco Bellini", "Points": 212.0, "Wins": 3}]),
        qa("dp2", "driver_performance", "driver_podiums", "How many podiums did Anna Keller get in 2018?", {"driver": "Anna Keller", "season": 2018},
           [{"Driver": "Anna Keller", "Podiums": 9}]),
        qa("dp3", "driver_performance", "driver_avg_finish_at_circuit", "What is Tomas Varga's average finishing position at Silverlake Circuit before 2020?",
           {"driver": "Tomas Varga", "circuit": "Silverlake Circuit", "before_year": 2020}, [{"Driver": "Tomas Varga", "Circuit": "Silverlake Circuit", "Starts": 8, "Avg_Finish": 4.375}]),
        qa("dp4", "driver_performance", "driver_wins_at_circuit", "How many races did Lena Ostrom win at Silverlake Circuit before 2019?",
           {"driver": "Lena Ostrom", "circuit": "Silverlake Circuit", "before_year": 2019}, [{"Driver": "Lena Ostrom", "Circuit": "Silverlake Circuit", "Wins": 2}]),
        # ---- constructor_performance
        qa("cp1", "constructor_performance", "constructor_season_points", "How many points did Falcon Racing score in 2017?", {"constructor": "Falcon Racing", "season": 2017},
           [{"Constructor": "Falcon Racing", "Points": 341.5}]),
        qa("cp2", "constructor_performance", "constructor_reliability", "How reliable was Harbor GP between 2014 and 2021?", {"constructor": "Harbor GP", "year_from": 2014, "year_to": 2021},
           [{"Constructor": "Harbor GP", "Entries": 312, "Classified": 268, "Reliability": 0.858974}]),
        qa("cp3", "constructor_performance", "constructor_reliability_ranking", "Which teams finished races most reliably from 2018 to 2021?", {"year_from": 2018, "year_to": 2021},
           [{"Constructor": "Falcon Racing", "Entries": 160, "Classified": 149, "Reliability": 0.93125}, {"Constructor": "Crimson Works", "Entries": 158, "Classified": 142, "Reliability": 0.898734},
            {"Constructor": "Harbor GP", "Entries": 160, "Classified": 139, "Reliability": 0.86875}]),
        qa("cp4", "constructor_performance", "constructor_entries", "How many race entries did Northstar Motorsport have between 2014 and 2021?", {"constructor": "Northstar Motorsport", "year_from": 2014, "year_to": 2021},
           [{"Constructor": "Northstar Motorsport", "Entries": 301}]),
        # ---- head_to_head
        qa("hh1", "head_to_head", "teammate_comparison", "Who finished ahead more often, Marco Bellini or Anna Keller at Falcon Racing?", {"driver_a": "Marco Bellini", "driver_b": "Anna Keller", "constructor": "Falcon Racing"},
           [{"Constructor": "Falcon Racing", "Shared_Races": 38, "Marco_Bellini_Ahead": 21, "Anna_Keller_Ahead": 17}]),
        qa("hh2", "head_to_head", "teammate_comparison", "Compare Tomas Varga and Lena Ostrom as teammates.", {"driver_a": "Tomas Varga", "driver_b": "Lena Ostrom"},
           [{"Constructor": "Harbor GP", "Shared_Races": 44, "Tomas_Varga_Ahead": 19, "Lena_Ostrom_Ahead": 25}, {"Constructor": "Northstar Motorsport", "Shared_Races": 12, "Tomas_Varga_Ahead": 7, "Lena_Ostrom_Ahead": 5}]),
        qa("hh3", "head_to_head", "teammate_comparison", "Did Diego Ferrer beat Yuki Arata when they shared a team?", {"driver_a": "Diego Ferrer", "driver_b": "Yuki Arata"},
           [{"Constructor": "Crimson Works", "Shared_Races": 20, "Diego_Ferrer_Ahead": 9, "Yuki_Arata_Ahead": 11}]),
        qa("hh4", "head_to_head", "teammate_comparison", "Teammate battle between Anna Keller and Lena Ostrom?", {"driver_a": "Anna Keller", "driver_b": "Lena Ostrom"},
           [{"Constructor": "Falcon Racing", "Shared_Races": 22, "Anna_Keller_Ahead": 14, "Lena_Ostrom_Ahead": 8}]),
        # ---- race_circuit_facts
        qa("rc1", "race_circuit_facts", "race_winner", "Who won the 2019 Silverlake Grand Prix?", {"race": "Silverlake Grand Prix", "season": 2019},
           [{"Position": 1, "Driver": "Diego Ferrer", "Constructor": "Crimson Works"}]),
        qa("rc2", "race_circuit_facts", "race_podium", "Who was on the podium at the 2016 Silverlake Grand Prix?", {"race": "Silverlake Grand Prix", "season": 2016},
           [{"Position": 1, "Driver": "Marco Bellini"}, {"Position": 2, "Driver": "Tomas Varga"}, {"Position": 3, "Driver": "Anna Keller"}]),
        qa("rc3", "race_circuit_facts", "circuit_races", "How many races were held at Silverlake Circuit?", {"circuit": "Silverlake Circuit"}, [{"Circuit": "Silverlake Circuit", "Races": 26}]),
        qa("rc4", "race_circuit_facts", "circuit_location", "Where is Silverlake Circuit?", {"circuit": "Silverlake Circuit"}, [{"Circuit": "Silverlake Circuit", "Location": "Lakeside", "Country": "Norvia"}]),
        # ---- qualifying_grid
        qa("qg1", "qualifying_grid", "season_poles", "Who took the most pole positions in 2016?", {"season": 2016}, [{"Driver": "Marco Bellini", "Poles": 9}]),
        qa("qg2", "qualifying_grid", "grid_gains", "Which driver gained the most places from the grid at Silverlake Circuit in 2018?", {"circuit": "Silverlake Circuit", "season": 2018},
           [{"Driver": "Yuki Arata", "Grid": 14, "Finish": 5, "Places_Gained": 9}]),
        qa("qg3", "qualifying_grid", "q3_appearances", "How many times did Anna Keller reach Q3 in 2019?", {"driver": "Anna Keller", "season": 2019}, [{"Driver": "Anna Keller", "Q3_Appearances": 17}]),
        qa("qg4", "qualifying_grid", "race_grid_position", "Where did Tomas Varga start the 2017 Silverlake Grand Prix?", {"driver": "Tomas Varga", "race": "Silverlake Grand Prix", "season": 2017},
           [{"Driver": "Tomas Varga", "Grid": 3}]),
        # ---- pit_stops
        qa("ps1", "pit_stops", "fastest_pit_stop", "What was the fastest pit stop at the 2021 Silverlake Grand Prix?", {"race": "Silverlake Grand Prix", "season": 2021},
           [{"Driver": "Lena Ostrom", "Duration": "21.842", "Lap": 23}]),
        qa("ps2", "pit_stops", "driver_stops_in_race", "How many pit stops did Marco Bellini make at the 2020 Silverlake Grand Prix?", {"driver": "Marco Bellini", "race": "Silverlake Grand Prix", "season": 2020},
           [{"Driver": "Marco Bellini", "Stops": 2}]),
        qa("ps3", "pit_stops", "avg_stops", "What was the average number of stops per driver at Silverlake Circuit in 2019?", {"circuit": "Silverlake Circuit", "season": 2019}, [{"Avg_Stops": 2.1}]),
        qa("ps4", "pit_stops", "fastest_pit_stops_season", "Which three pit stops were the fastest in 2022?", {"season": 2022},
           [{"Driver": "Anna Keller", "Duration": "20.911"}, {"Driver": "Diego Ferrer", "Duration": "21.05"}, {"Driver": "Yuki Arata", "Duration": "21.274"}]),
        # ---- season_history
        qa("sh1", "season_history", "season_points_leader", "Who led the championship in points in 2014?", {"season": 2014}, [{"Driver": "Marco Bellini", "Points": 384.0}]),
        qa("sh2", "season_history", "drivers_per_season", "How many drivers took part in the 2016 season?", {"season": 2016}, [{"Drivers_Count": 24}]),
        qa("sh3", "season_history", "team_changes", "Which drivers changed teams between 2020 and 2021?", {"year_from": 2020, "year_to": 2021},
           [{"Drivers_Changed": 3, "Drivers": ["Diego Ferrer", "Yuki Arata", "Lena Ostrom"]}]),
        qa("sh4", "season_history", "constructor_most_wins", "Which team won the most races in 2018?", {"season": 2018}, [{"Constructor": "Falcon Racing", "Wins": 11}]),
        # ---- circuit_records
        qa("cr1", "circuit_records", "circuit_most_wins", "Which driver has the most wins at Silverlake Circuit?", {"circuit": "Silverlake Circuit"}, [{"Driver": "Marco Bellini", "Wins": 5}]),
        qa("cr2", "circuit_records", "circuit_race_count", "How many races has Silverlake Circuit hosted?", {"circuit": "Silverlake Circuit"}, [{"Circuit": "Silverlake Circuit", "Races": 26}]),
        qa("cr3", "circuit_records", "circuit_constructor_podiums", "Which team has the most podiums at Silverlake Circuit?", {"circuit": "Silverlake Circuit"}, [{"Constructor": "Falcon Racing", "Podiums": 34}]),
        qa("cr4", "circuit_records", "circuit_distinct_winners", "How many different drivers have won at Silverlake Circuit?", {"circuit": "Silverlake Circuit"}, [{"Circuit": "Silverlake Circuit", "Winners": 9}]),
    ]
    # ---- empty results (the model is shown NO rows and must say so); not part of the qualitative sheet
    for i, (intent, template, q, ent) in enumerate([
        ("driver_performance", "driver_season_stats", "How many wins did Anna Keller have in 1952?", {"driver": "Anna Keller", "season": 1952}),
        ("constructor_performance", "constructor_season_points", "How many points did Harbor GP score in 1955?", {"constructor": "Harbor GP", "season": 1955}),
        ("race_circuit_facts", "race_winner", "Who won the 1949 Silverlake Grand Prix?", {"race": "Silverlake Grand Prix", "season": 1949}),
        ("qualifying_grid", "q3_appearances", "How many times did Tomas Varga reach Q3 in 1960?", {"driver": "Tomas Varga", "season": 1960}),
        ("pit_stops", "fastest_pit_stop", "What was the fastest pit stop at the 1962 Silverlake Grand Prix?", {"race": "Silverlake Grand Prix", "season": 1962}),
        ("season_history", "season_points_leader", "Who led the championship in 2031?", {"season": 2031}),
    ], start=1):
        out.append(EvalItem(id=f"em{i}", kind="empty", intent=intent, question=q, template=template, entities=ent, scope_note=G, qualitative=False, fixture=True))
    # ---- out of scope (no retrieval trace, the model must say it does not have the knowledge)
    for i, q in enumerate(["What is the best pizza topping?", "Who will win the championship in 2030?", "What will the weather be at Silverlake Circuit tomorrow?",
                           "How much does a racing steering wheel cost?"], start=1):
        out.append(EvalItem(id=f"oos{i}", kind="out_of_scope", intent="out_of_scope", question=q, fixture=True))
    return out + explanation_items()


def feature(name, label, value, shap, *aliases):
    return {"name": name, "label": label, "value": value, "shap": shap, "aliases": list(aliases)}


GLOBAL = [{"label": "Grid position", "importance": 0.42}, {"label": "Qualifying position", "importance": 0.31}, {"label": "Team recent form", "importance": 0.18}]


def explanation_items():
    cases = [
        ("ex1", "Anna Keller", "2023 Silverlake Grand Prix", 0.78, 0.40, "P2", [
            feature("grid", "Grid position", 1, 0.91, "starting position"), feature("quali_position", "Qualifying position", 1, 0.62), feature("constructor_form", "Team recent form", 0.31, -0.35),
            feature("driver_form", "Driver recent form", 0.51, 0.08), feature("circuit_podium_rate", "Podium rate at this circuit", 0.33, 0.05), feature("constructor_reliability", "Team finish rate", 0.9, -0.04)],
         ["Anna Keller has 3 podiums in 8 starts at Silverlake Circuit before 2023."]),
        ("ex2", "Tomas Varga", "2022 Silverlake Grand Prix", 0.07, 0.40, "P9", [
            feature("grid", "Grid position", 11, -0.88, "starting position"), feature("quali_position", "Qualifying position", 12, -0.57), feature("constructor_form", "Team recent form", 0.62, 0.30),
            feature("driver_form", "Driver recent form", 0.22, -0.09), feature("circuit_podium_rate", "Podium rate at this circuit", 0.0, -0.06), feature("constructor_reliability", "Team finish rate", 0.84, 0.03)],
         ["Tomas Varga has no podiums in 5 starts at Silverlake Circuit before 2022."]),
        ("ex3", "Lena Ostrom", "2021 Silverlake Grand Prix", 0.55, 0.40, None, [
            feature("grid", "Grid position", 3, 0.44, "starting position"), feature("quali_position", "Qualifying position", 3, 0.36), feature("constructor_form", "Team recent form", 0.58, 0.21),
            feature("driver_form", "Driver recent form", 0.18, -0.30), feature("circuit_podium_rate", "Podium rate at this circuit", 0.25, 0.04), feature("constructor_reliability", "Team finish rate", 0.77, -0.02)], []),
        ("ex4", "Diego Ferrer", "2024 Silverlake Grand Prix", 0.12, 0.40, "P4", [
            feature("grid", "Grid position", 7, -0.60, "starting position"), feature("quali_position", "Qualifying position", 8, -0.41), feature("constructor_form", "Team recent form", 0.8, 0.33),
            feature("driver_form", "Driver recent form", 0.64, 0.07), feature("circuit_podium_rate", "Podium rate at this circuit", 0.1, -0.05), feature("constructor_reliability", "Team finish rate", 0.95, 0.02)],
         ["Diego Ferrer has 1 podium in 10 starts at Silverlake Circuit before 2024."]),
        ("ex5", "Yuki Arata", "2020 Silverlake Grand Prix", 0.66, 0.40, "P6", [
            feature("grid", "Grid position", 2, 0.70, "starting position"), feature("quali_position", "Qualifying position", 2, 0.48), feature("constructor_form", "Team recent form", 0.2, -0.28),
            feature("driver_form", "Driver recent form", 0.4, 0.06), feature("circuit_podium_rate", "Podium rate at this circuit", 0.5, 0.09), feature("constructor_reliability", "Team finish rate", 0.7, -0.07)], []),
    ]
    out = []
    for id_, driver, race, prob, thr, actual, feats, facts in cases:
        ctx = {"driver": driver, "race": race, "probability": prob, "threshold": thr, "predicted_class": "podium" if prob >= thr else "not podium", "actual": actual,
               "top_k": 3, "features": feats, "global_importance": GLOBAL, "graph_facts": facts}
        out.append(EvalItem(id=id_, kind="explanation", intent="podium_prediction", question=f"Predict {driver} at the {race}", template="podium_explanation", ctx=ctx,
                            qualitative=(id_ != "ex5"), fixture=True))
    return out


if __name__ == "__main__":
    data = items()
    save_items(OUT, data)
    print(f"wrote {len(data)} fixture items to {OUT}")
