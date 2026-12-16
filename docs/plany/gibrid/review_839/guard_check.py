"""Synthetic839 lineage/caller gates; no real source/model read."""
from pathlib import Path
from unittest.mock import patch
import sys,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import input839 as unit
with tempfile.TemporaryDirectory() as temporary:
    repo=Path(temporary);root=repo/'docs/plany/gibrid';sealed={};old={}
    fitted=dict(passed=True,files=54,solvers=144,forecast_values=308040,personal=918,raw_S01_selected_targets=True,canonical_h_anchor=True,gates=[{'passed':1}]*6)
    files=[*unit.FORMULAS,'kartochki/K842_krug839.md','early_838_inputs/manifest.json','early_838/manifest.json','review_838/input_validation.json','review_838/fit_validation.json']
    for name in files:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(fitted) if name.endswith('fit_validation.json') else '{}');sealed[path.resolve()]=path.read_bytes()
        if name in unit.FORMULAS:old[name]=path.read_bytes()
    for name in unit.CODE_PATHS:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('pure synthetic code');sealed[path.resolve()]=path.read_bytes()
    caller=repo/'reader.py';caller.write_text('synthetic frozen caller');sealed[caller.resolve()]=caller.read_bytes()
    def frozen(path):assert path.read_bytes()==sealed[path.resolve()],'not frozen'
    def git(cmd,**kwargs):
        commit,path=cmd[2].split(':',1);assert commit==unit.MATH_COMMIT
        return old[str(Path(path).relative_to('docs/plany/gibrid'))]
    with patch.multiple(unit,ROOT=root,REPO=repo,previous_guard=lambda:{'pure':True},frozen=frozen),patch.object(unit.subprocess,'check_output',git):
        assert unit.guard(caller)['math_source_commit']=='a07d742a0'
        caller.write_text('changed')
        try:unit.guard(caller)
        except AssertionError:pass
        else:raise AssertionError('unfrozen caller accepted')
        caller.write_bytes(sealed[caller.resolve()]);p=root/unit.FORMULAS[0];p.write_text('changed in current HEAD');sealed[p.resolve()]=p.read_bytes()
        try:unit.guard(caller)
        except AssertionError as error:assert 'V2 mathematical contract' in str(error)
        else:raise AssertionError('postmath replacement accepted')
print('PASS fake839 V2 lineage/frozen caller/prior fit source certificates; no real reader')
