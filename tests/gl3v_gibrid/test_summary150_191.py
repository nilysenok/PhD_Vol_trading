from pathlib import Path
import importlib.util
import numpy as np
spec=importlib.util.spec_from_file_location('summary',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/summary150_191.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_gates_are_independent_and_p_strict():
    facts=[.301,.5,.69,.22,.33,.38]
    result=a.classification(facts,[.001,.001,.001])
    assert result['plan2'] and not result['plan1'] and not result['plan3']
    assert not a.classification(facts,[.001,.001,.01])['plan2']


def test_goal_equality_and_full_vs_test_counts():
    result=a.classification(a.TARGET,[.1,.1,.1])
    assert result['goals']==6 and result['plan3'] and not result['plan2']
    facts=a.TARGET.copy();facts[3:]+=1
    result=a.classification(facts,[.1,.1,.1])
    assert result['goals']==3 and result['goals_full']==3 and result['goals_T2019']==0
    facts=a.BEST.copy();result=a.classification(facts,[.1,.1,.1]);assert not result['plan0']
