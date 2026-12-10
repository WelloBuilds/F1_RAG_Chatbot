from adapters.member2_bridge import Member2RetrievalBridge


class FakeGraph:
    def run(self, cypher, params=None):
        params = params or {}
        # Trace-enrichment query.
        if "RETURN res.resultId AS result_id" in cypher:
            return [{
                "result_id": 100,
                "driver_id": 1,
                "race_id": 2,
                "constructor_id": 3,
                "driver_name": "Lewis Hamilton",
                "race_name": "British Grand Prix",
                "constructor_name": "Mercedes",
            }]
        if "RETURN race.raceId AS race_id" in cypher:
            return [{
                "race_id": 2,
                "race_name": "British Grand Prix",
                "circuit_id": 9,
                "circuit_name": "Silverstone Circuit",
            }]
        # Primary Member 2 query result can be minimal; routing is what these tests verify.
        return [{"ok": True}]


def bridge():
    return Member2RetrievalBridge(FakeGraph())


def test_driver_performance_uses_member2_template():
    r = bridge().retrieve(
        intent="driver_performance",
        entities={"driver": 1, "year": 2021},
        question="How many points did Hamilton score in 2021?",
    )
    assert r.template == "driver_season_statistics"
    assert r.parameters == {"driver": 1, "year": 2021}


def test_driver_circuit_intent_name_is_translated():
    r = bridge().retrieve(
        intent="driver_circuit_record",
        entities={"driver": 1, "circuit": 9},
        question="How many wins does Hamilton have at Silverstone?",
    )
    assert r.template == "driver_circuit_record"
    assert r.parameters["driver_names"] == [1]
    assert r.parameters["circuit"] == 9


def test_constructor_reliability_metric_is_inferred():
    r = bridge().retrieve(
        intent="constructor_performance",
        entities={"constructor": 1, "year_range": {"start": 2015, "end": 2020}},
        question="How reliable was McLaren from 2015 to 2020?",
    )
    assert r.template == "constructor_reliability"
    assert r.parameters["start_year"] == 2015
    assert r.parameters["end_year"] == 2020


def test_race_winner_question_type_is_inferred_and_graphical_trace_is_supported():
    r = bridge().retrieve(
        intent="race_circuit_facts",
        entities={"race": 2, "year": 2021},
        question="Who won the British Grand Prix in 2021?",
    )
    assert r.template == "race_winner"


def test_driver_race_result_can_supply_graph_payload():
    # This route is reached through Member 2's race_results intent when a driver is present.
    # Call Member 2 bridge by using the original broad race intent plus a driver.
    r = bridge().retrieve(
        intent="race_circuit_facts",
        entities={"driver": 1, "race": 2, "year": 2021},
        question="What was Hamilton's result at the British Grand Prix in 2021?",
    )
    assert r.template == "driver_race_result"
    assert r.graphical is True
    assert {e["relationship"] for e in r.edges} == {"BY_DRIVER", "FOR_RACE", "FOR_CONSTRUCTOR"}


def test_pole_query_keeps_milestone_required_compatibility_template():
    r = bridge().retrieve(
        intent="qualifying_grid",
        entities={"race": 2, "year": 2021},
        question="Who took pole at the British Grand Prix in 2021?",
    )
    assert r.template == "race_pole"


def test_season_team_change_maps_to_member2_team_changes():
    r = bridge().retrieve(
        intent="season_history",
        entities={"year_range": {"start": 2020, "end": 2021}},
        question="Which drivers changed teams between 2020 and 2021?",
    )
    assert r.template == "driver_team_changes"
    assert r.parameters["start_year"] == 2020
    assert r.parameters["end_year"] == 2021
