import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('d0audit',Path(__file__).with_name('audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_direct_bootstrap_reference():
    d=np.array([.1,-.2,.3,.05,-.17])
    count,p,sha=a.bootstrap(d,37,2)
    starts=np.random.Generator(np.random.PCG64(6006)).integers(0,5,size=(37,3),dtype=np.int64)
    sums=[]
    for row in starts:
        sample=[]
        for start in row:
            sample.extend([d[start]-d.mean(),d[(start+1)%5]-d.mean()])
        sums.append(sum(sample[:5]))
    expected=sum(abs(x)>=abs(d.sum())-1e-14 for x in sums)
    assert count==expected and p==(1+expected)/38
    assert a.bootstrap(d,37,2)==(count,p,sha)


def test_zero_null_ties_include_all():
    count,p,_=a.bootstrap(np.zeros(25),31,22)
    assert count==31 and p==1


def test_lag_decomposition_direct():
    d=np.sin(np.arange(100))+0.2
    result,gamma,parts=a.decomposition(d,22)
    assert result['lag']==21
    c=d-d.mean()
    for j in range(22):np.testing.assert_allclose(gamma[j],sum(c[i]*c[i-j] for i in range(j,100))/100,rtol=1e-14,atol=1e-14)
    assert result['lrv']==parts.sum()
    np.testing.assert_allclose(parts[1:],2*(1-np.arange(1,22)/22)*gamma[1:])


def test_concentration_and_remove_largest():
    d=np.array([.3,-.1,.2,-.01]*40)
    s,_,_=a.decomposition(d,1)
    assert s['positive_dates']==80
    np.testing.assert_allclose(s['sum_without_largest_positive'],sum(d)-.3)
    np.testing.assert_allclose(s['max_abs_share'],.3/sum(abs(d)))
