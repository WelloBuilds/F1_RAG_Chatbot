from adapters.graph_retrieval_service import GraphRetrievalService

class FakeGraph:
    def __init__(self):
        self.calls=[]
    def run(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        return []

def test_driver_podium_route():
    g=FakeGraph(); r=GraphRetrievalService(g).retrieve(
        intent='driver_performance', entities={'driver':1,'year':2021}, question='How many podiums did Hamilton get in 2021?')
    assert r.template == 'driver_podiums'
    assert r.parameters == {'driver':1,'year':2021}

def test_head_to_head_qualifying_route():
    g=FakeGraph(); r=GraphRetrievalService(g).retrieve(
        intent='head_to_head', entities={'driver':20,'driver2':5}, question='Who beat whom more often in qualifying?')
    assert r.template == 'head_to_head_qualifying'

def test_standings_is_refused_without_query():
    g=FakeGraph(); r=GraphRetrievalService(g).retrieve(
        intent='season_history', entities={'year':2019}, question='Who led the championship in 2019?')
    assert r.answerable is False
    assert not g.calls

def test_grid_gain_parameterized():
    g=FakeGraph(); r=GraphRetrievalService(g).retrieve(
        intent='qualifying_grid', entities={'race':1050}, question='Who gained the most places from the grid?')
    assert r.template == 'grid_gain'
    assert r.parameters == {'race':1050}
    assert '$race' in r.cypher
