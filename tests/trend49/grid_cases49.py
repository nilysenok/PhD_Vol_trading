"""Exact eight declared trials, old catalogue/control preservation, degree2 K."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
HERE=Path(__file__).resolve().parent


def test_declared8_exact_independent_GRID_and_degree2(api):
    expected=json.loads((HERE/'GRID49.json').read_text());G=api['G'];actual=G.krug49()
    assert len(actual)==8 and [p.name for p in actual]==[r['name'] for r in expected['rows']]
    assert G.HISTORY_CAP49==129
    for p,r in zip(actual,expected['rows']):
        assert p.fam==r['family'] and G.parse_name(p.name)==('teacher',r['a'],r['r'],r['suffix'])
        assert set(G.neighbours_names(p.name))==set(r['neighbours']) and len(G.neighbours_names(p.name))==2
        assert p.q49_a==r['a'] and p.q49_r==r['r']
    assert G.family_nodes('G49A')==[p.name for p in actual[:4]]


@pytest.mark.parametrize('a,r',[(True,0),(1,True),(0,0),(3,0),(1,2),(1.,0)])
def test_grid_strict_own_domains(api,a,r):
    with pytest.raises(ValueError):api['G'].make49('G49A',a,r)


def test_old_catalogue_prefix_descriptor_identity_and_six_control_descriptors(api):
    old=api['G48'].all_by_name48();new=api['G'].all_by_name49()
    assert list(new)[:len(old)]==list(old)
    for name,p in old.items():assert new[name]==p
    controls=[api['G48'].S3H,api['G48'].S4X,api['G48'].S4W,api['G48'].CONTROL,
        api['G48'].make48('G48A',2,1).name,api['G48'].make48('G48A',2,1).name[:-3]]
    assert len(set(controls))==6
    assert all(new[n]==old[n] for n in controls)


def test_complete_family_actual_K_formula_degree2(api):
    pts=api['G'].krug49();values={p.name:float(i) for i,p in enumerate(pts)}
    edges={p.name:api['G'].neighbours_names(p.name) for p in pts}
    actual=api['RUN'].k_values49(values,edges)
    for n in values:assert actual[n]==float(np.mean([values[n],*[values[x] for x in edges[n]]]))
