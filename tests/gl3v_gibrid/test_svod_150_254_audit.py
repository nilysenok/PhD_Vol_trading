from pathlib import Path
import importlib.util
import numpy as np
s=importlib.util.spec_from_file_location('svod',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/svod_150_254.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def test_goals_nonstrict_improvements_strict_and_exact_equalities():
 v=a.GOAL.copy();r=a.flags(v,[.001]*3,[1]*3,v)
 assert r['targets']==6 and r['level3'] and r['equal']==6 and r['better']==0
 changed=v.copy();changed[0]=np.nextafter(v[0],np.inf)
 r=a.flags(changed,[.001]*3,[1]*3,v)
 assert r['targets']==5 and not r['level3'] and r['worse']==1 and r['equal']==5

def test_significance_strict_p_and_positive_direction():
 assert not a.flags(a.GOAL,[.001,.001,.01],[1,1,1],a.GOAL)['level2']
 assert not a.flags(a.GOAL,[.001]*3,[1,0,1],a.GOAL)['level2']
 assert a.flags(a.GOAL,[.001]*3,[1,1,1],a.GOAL)['level2']

def test_best_component_strict_and_full_test_separate():
 r=a.flags(a.BEST,[.001]*3,[1]*3,a.BEST+1.)
 assert r['beats_best']==0 and not r['level0']
 assert r['improve_full'] and r['improve_test'] and r['improve_all']
