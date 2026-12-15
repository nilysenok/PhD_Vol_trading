import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, severity603 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_history():
    panel,names,d = fixture()
    result = f.inputs(panel,names,d[70:80])
    changed = panel.copy()
    changed.loc[changed.date>=pd.Timestamp(d[79]),['rv','jump']] = 1.e-20
    for q in (changed,panel[panel.date<pd.Timestamp(d[79])]):
        for a,b in zip(result,f.inputs(q,names,d[70:80])):
            np.testing.assert_array_equal(a,b)
    x,m = f.inputs(panel,names,d[40:90])
    assert not (m[:,3]&(1<<3)).any()
    assert not (m[6:8,3]&(1<<2)).any()
    assert m[40,0] and not m[41,0]
    b = np.ones(x.shape[:2])
    i,tp,z,k = f.past(panel,names,d[40:90],5,b,b,x)
    assert not ((i==0)&(tp==d[80])).any()
    assert not ((i==2)&(tp==d[45])).any()
    assert ((k>=0)&(k<=7)).all()


@pytest.mark.parametrize('n',[0,21,22,44])
def test_cells(n):
    v = np.arange(n).astype('datetime64[D]')
    y = np.arange(n)%3*1.
    k = np.arange(n)%5
    tag,out,rows = f.conditional(y,k)
    assert (tag=='ok')==(n>=22)
    assert rows[-1]['nk']==0
    assert rows[-1]['high']==n//3
    np.testing.assert_allclose(out['A'][-1],out['C'][-1])
    if n:
        with pytest.raises(ValueError):
            f.estimate([(k*0,v,y,k)],['a'],v[-1])
    assert f.conditional(y*0+1.,k)[0]==('single' if n>=22 else 'short')


def test_actions():
    k = np.arange(60)%8
    a,b,_ = f.conditional(np.array([0.,1.,1.e5]*20),k)
    x = np.zeros((3,1,2,3),int)
    x[0,0,1] = 1
    x[2] = -1
    base = np.ones((3,1))
    outputs,info = f.issue(x,base,base,[(a,b)],['a'])
    for s in outputs:
        assert outputs[s][2,0]==1.
    assert outputs['PE'][0,0]==outputs['P'][1,0]
    assert outputs['P'][0,0]==b['P'][7]
    assert all(r['missing_x']==1 for r in info)
    z = f.breakdown({r:float(i) for i,r in enumerate(f.RULES)})
    assert sum(z[r] for r in f.SETS)==z['total']
    assert z['outU']==-1.
