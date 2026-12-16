"""Synthetic R1 lineage/freeze gates only; no real source/model read."""
from pathlib import Path
from unittest.mock import patch
import sys,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import input838 as guard
with tempfile.TemporaryDirectory() as temporary:
    repo=Path(temporary);root=repo/'docs/plany/gibrid';sealed={};pre837={}
    names=[*guard.FORMULAS,'kartochki/K841_krug838.md','early_835/manifest.json','early_837/manifest.json','review_837/validation.json']
    previous=dict(passed=True,files=54,source_horizon_passed=True,raw_S01_target_passed=True)
    for name in names:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
        content=json.dumps(previous) if name=='review_837/validation.json' else '{}'
        path.write_text(content);sealed[path]=path.read_bytes()
        if name in guard.FORMULAS:pre837[name]=path.read_bytes()
    for name in guard.CODE_PATHS:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic code');sealed[path]=path.read_bytes()
    caller=repo/'runner.py';caller.write_text('registered runner');sealed[caller]=caller.read_bytes()
    def frozen(path):assert path.read_bytes()=={key.resolve():value for key,value in sealed.items()}[path.resolve()],'not frozen'
    def git(cmd,**kwargs):
        commit,path=cmd[2].split(':',1);assert commit==guard.DESIGN_COMMIT
        return pre837[str(Path(path).relative_to('docs/plany/gibrid'))]
    admission=dict(source_model_admission=True,predictor_admission=False)
    with patch.multiple(guard,ROOT=root,REPO=repo,source_guard=lambda:admission,frozen=frozen),patch.object(guard.subprocess,'check_output',git):
        assert guard.guard(caller)['formula_source_commit']=='f9955b590'
        caller.write_text('changed')
        try:guard.guard(caller)
        except AssertionError:pass
        else:raise AssertionError('unfrozen caller accepted')
        caller.write_bytes(sealed[caller])
        formula=root/guard.FORMULAS[0];formula.write_text('changed even in current HEAD');sealed[formula]=formula.read_bytes()
        try:guard.guard(caller)
        except AssertionError as error:assert 'pre-837-outcome' in str(error)
        else:raise AssertionError('post-outcome formula replacement accepted')
        formula.write_bytes(pre837[guard.FORMULAS[0]]);sealed[formula]=formula.read_bytes()
        admission['predictor_admission']=True
        try:guard.guard(caller)
        except AssertionError:pass
        else:raise AssertionError('mixed source/predictor gate accepted')
print('PASS synthetic838 source/predictor separation/frozen caller/exact pre837formula lineage; no real input')
