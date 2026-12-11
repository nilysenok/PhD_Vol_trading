"""Actual source-copy mutants; production and frozen sources are never edited."""
import importlib.util
from pathlib import Path
import pandas as pd
import pytest
from c109_independent_fit import fit_integer
from c109_independent_fixtures import selected_samples,execution_case

BASE=Path(__file__).parent


def load_mutant(tmp_path,module,before,after):
    source=(BASE/f'c109_{module}.py').read_text()
    if source.count(before)!=1 or before==after:
        raise AssertionError('mutation source anchor changed/notunique')
    path=tmp_path/f'{module}_mutant.py';path.write_text(source.replace(before,after))
    spec=importlib.util.spec_from_file_location('c109_mutant_'+module,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def model_mutant(tmp_path,kind):
    anchors={
        'quarter':('round_even_ratio(total, 4*mass)','round_even_ratio(total, 3*mass)'),
        'weighted_minleaf':('if min(nl, nr) < min_leaf:','if min(wl, wr) < min_leaf or min(nl, nr) == 0:'),
        'tie':('numerator*best[3] > best[2]*denominator','numerator*best[3] >= best[2]*denominator'),
        'float_gain':('numerator*best[3] > best[2]*denominator','float(numerator/denominator) > float(best[2]/best[3])')}
    module=load_mutant(tmp_path,'models',*anchors[kind])
    x=[[0]*8]*100+[[7]*8]*100;y=[-4]*100+[4]*100;w=[1]*100+[3]*100
    if kind=='weighted_minleaf':
        x=[[0]*8]*99+[[7]*8]*100;y=[-40]*99+[40]*100;w=[10000]*99+[1]*100
    if kind=='float_gain':
        magnitude=10**40;x=[];y=[]
        for a,b,target in ((0,0,-magnitude),(0,7,1),(7,0,0),(7,7,magnitude)):
            x.extend([[a,b,3,3,3,3,3,3]]*100);y.extend([target]*100)
        w=[1]*len(y)
    expected=fit_integer(x,y,weights=w,stages=2)
    actual=module.fit_integer(x,y,weights=w,stages=2)
    with pytest.raises(AssertionError):
        assert actual['trees']==expected['trees']


def cutoff_mutant(tmp_path,month):
    module=load_mutant(tmp_path,'training','pd.to_datetime(samples.label_end) < cutoff',
                       'pd.to_datetime(samples.label_end) <= cutoff')
    samples=selected_samples();cutoff=pd.Timestamp(2015,month,1)
    samples.loc[0,'label_end']=cutoff
    correct=module.fit_cutoff.__globals__['MIN_TRAIN']
    assert correct==1000
    assert module.fit_cutoff(samples,'S5-1',cutoff)['valid']
    from c109_independent_training import fit_cutoff
    assert fit_cutoff(samples,'S5-1',cutoff)['reason']=='cold_train'


def utility_mutant(tmp_path):
    module=load_mutant(tmp_path,'teacher','result.net.to_numpy(float) > 0',
                       'result.net.to_numpy(float) >= 0')
    rows=pd.DataFrame(dict(net=[0.,0.],eksp=[1.,0.]))
    assert module.utility_days(rows).u.tolist()==[1,0]
    from c109_independent_teacher import utility
    assert [r['u'] for r in utility(rows)]==[-1,0]


def fee_mutant(tmp_path):
    module=load_mutant(tmp_path,'execution','fee=.0005*abs(target-old)','fee=0.*abs(target-old)')
    frames,opps,schedule=execution_case('S5-1')
    result=module.execute(frames,opps,schedule,'S5-1')
    assert any(r['ledger'].fee.sum()!=.001 for r in result.values())


def ridge_mutant(tmp_path):
    module=load_mutant(tmp_path,'ridge','matrix[j][j] += 4*len(bins)','matrix[j][j] += 3*len(bins)')
    from c109_independent_ridge import fit_ridge
    x=[[0]+[3]*7,[7]+[3]*7];y=[-10,18]
    assert module.fit_ridge(x,y)['coefficients']!=fit_ridge(x,y)['coefficients']
