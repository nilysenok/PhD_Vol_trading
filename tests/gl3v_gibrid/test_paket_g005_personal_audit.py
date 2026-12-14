import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('personal_packet_audit',Path('docs/plany/gibrid/proverka/paket_g005_personal_audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_attribution_preserves_state_factor_and_dividend_scaling():
    K=np.array([1.]);L=np.array([4.]);M=np.array([3.]);D=np.array([.1]);w=np.array([.25]);C=np.array([2.])
    wK,wL,k,l,d=a.attribution(K,L,M,D,w,C)
    np.testing.assert_allclose(wK+wL,C*M)
    np.testing.assert_allclose([wK.item(),wL.item(),d.item()],[1.5,4.5,.2])
    np.testing.assert_allclose(k+l+d,(M*((1-w)*L+w*K)+D)*C)


def test_boundary_weights_do_not_leave_direct_other_component():
    K=np.array([2.,2.]);L=np.array([4.,4.]);M=np.array([3.,3.]);w=np.array([0.,1.]);C=np.array([.5,2.])
    wK,wL,k,l,d=a.attribution(K,L,M,np.array([.1,.1]),w,C)
    assert wK[0]==0 and wL[1]==0
    np.testing.assert_allclose(k+l+d,[6.05,12.2])


def test_reconstruction_keeps_w_and_C_independent_of_scaled_weights(monkeypatch):
    raw=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-03']),'tp':pd.to_datetime(['2019-01-04']),'rv':[1.]})
    monkeypatch.setattr(a.a150.prev,'source',lambda period,h:raw)
    def forecast(p,h,n,events,prices):
        w={150:.25,151:0.,152:.5}[n];C={150:1.,151:2.,152:np.sqrt(2)}[n]
        f=(2*((1-w)*3+w*1)+.1)*C
        return {r:p.assign(M=2.,D=.1,w=w,C=C,**{f'H{n}_{r}':f}) for r in a.a150.RULES[n]}
    monkeypatch.setattr(a.a150,'forecasts',forecast)
    p,values=a.reconstructed('synthetic',1,None,None,None)
    assert set(values)==set(a.RULES) and len(values)==9
    for n in (150,151,152):
        f,M,D,w,C=values[f'H{n}_P5']
        np.testing.assert_allclose(f,(M*((1-w)*3+w*1)+D)*C)
        assert w[0]=={150:.25,151:0.,152:.5}[n]
