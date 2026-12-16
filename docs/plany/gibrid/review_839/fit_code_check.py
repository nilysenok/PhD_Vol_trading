"""Pure/fake839 fit orchestration checks; no historical response or control reads."""
from pathlib import Path
from unittest.mock import patch
import sys,ast
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import fit839 as caller,fitcore839 as primary,core839,codec839
from docs.plany.gibrid.prospective_839.fit_synthetic import fixture
class StopGate(Exception):pass
def stop(*args,**kwargs):raise StopGate
def forbidden(*args,**kwargs):raise AssertionError('NPZ before gate')
with patch.object(caller,'guard',stop),patch.object(caller.np,'load',forbidden):
    try:caller.preflight()
    except StopGate:pass
    else:raise AssertionError('caller source gate omitted')
with patch.object(caller,'preflight',stop),patch.object(caller.np,'load',forbidden):
    try:caller.run()
    except StopGate:pass
    else:raise AssertionError('run reader before preflight')
for m,confounded in [(8,False),(9,False),(9,True)]:
    a,r,C=fixture(m,confounded);before=C.copy();original=core839.solve
    with patch.object(core839,'solve',wraps=original) as spy:result=primary.fit_issue(a,r,C)
    assert spy.call_count==(0 if m<9 else 1 if confounded else 2)
    np.testing.assert_array_equal(result['forecasts'][0],before);np.testing.assert_array_equal(C,before)
    for key,value in result.items():assert value.dtype.kind!='O',key
    assert result['coefficient_issue_projection'].item().startswith('float64')
    if m<9:
        assert not result['fitted'].any() and np.isnan(result['certificate']).all()
        for head in ('I','S'):assert not result[head+'_beta_decimal'].size
    elif confounded:
        assert result['fitted'].tolist()==[True,False] and result['parameter_source'][1]=='I' and result['certificate_scope'][1]=='I_ONLY'
        assert np.isnan(result['certificate'][1]).all() and not result['S_beta_decimal'].size
        np.testing.assert_array_equal(result['forecasts'][1],result['forecasts'][2]);np.testing.assert_array_equal(result['forecasts'][1],result['forecasts'][3])
    else:
        for k,head in enumerate(('I','S')):
            beta=codec839.decode({key:result[head+'_'+key] for key in ('beta_decimal','beta_decimal_precision')})
            spec=core839.design(a['train_i'],a['train_s'],a['train_z'],a['train_c'],a['train_q'],a['active'],head)
            cert=core839.moments(spec['x'],r,spec['weights'],spec['pen'],beta)
            assert float(abs(cert['gradient']).max())==result['certificate'][k,primary.CERT.index('gradient_inf')]<=1.e-11
    mask=a['eligible'];np.testing.assert_allclose((result['uncapped'][2]-result['uncapped'][3])[mask],result['structural_delta_contrast'][mask],atol=1.e-14)
# 835 producer has target_anchor but no scalar h: no archive['h'] may recur.
tree=ast.parse(Path(caller.__file__).read_text())
for node in ast.walk(tree):
    if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='archive' and isinstance(node.slice,ast.Constant):
        assert node.slice.value!='h'
run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
functions=[n for n in ast.walk(run) if isinstance(n,ast.Call)]
start=min(n.lineno for n in functions if isinstance(n.func,ast.Name) and n.func.id=='preflight')
assert all(n.lineno>start for n in functions if isinstance(n.func,ast.Attribute) and n.func.attr=='load')
print('PASS independent pure/fake839 fit gates, C immutable, cold/rank-I-only state, exact decoded certificate, private K, native835 schema')
