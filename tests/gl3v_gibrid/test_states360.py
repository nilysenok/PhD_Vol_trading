import json
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug360_362 import states,fit,paths,PATH,log_steps


def test_incomplete_and_exact_threshold():
    d = pd.date_range('2015-01-01',periods=3)
    a = pd.MultiIndex.from_product([d,range(17)],names=['date','ticker']).to_frame(index=False)
    a = a.assign(rv=1.,jump=.5,rsv_neg=.5)
    a.loc[17,'jump'] = np.nan
    p = a.iloc[-1:].copy()
    q = states(p,a,361)
    assert q.source_date.iat[0]==d[0] and q.early_group.iat[0]==3
    for n in (360,362):
        assert states(p,a,n).early_group.iat[0]==2
    a.loc[a.date==d[-1],'jump'] = 0
    pd.testing.assert_frame_equal(states(p,a,361),q)


def test_jump_denominator():
    p = pd.DataFrame(dict(B=1.,ticker='A',early_group=[0,0,1],y=1.,target_jump=[0.,0.,.5]))
    table = fit(p)
    assert table['A']['0'][2]==.5
    t = paths(p,table)
    np.testing.assert_allclose(log_steps(t).sum(axis=1),np.log(t[:,3]/t[:,0]))
    np.testing.assert_array_equal(log_steps(t).sum(axis=1),0.)
    unequal = np.array([[1.,2.,3.,5.]])
    np.testing.assert_array_equal(log_steps(unequal),np.log(unequal[:,1:]/unequal[:,:-1]))
    assert fit(p.assign(target_jump=0.))['A']['0']==[1.,0.,0.]


def test_cutoffs():
    data = json.loads(PATH.read_text())
    for name,y in [('full','2016'),('T2019','2018')]:
        for row in data[name].values():
            for a in row.values():
                assert a['last_train']<y and a['first_val'].startswith(y)
                assert a['active']==(a['conditional']<a['base'])
