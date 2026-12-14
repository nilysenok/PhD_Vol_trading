import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('dvca_packet_audit',Path('docs/plany/gibrid/proverka/paket_g005_dvca_audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_direct_harj_weight_zero_and_dividend_is_not_rescaled():
    m=np.array([2.]);L=np.array([3.]);D=np.array([.08])
    first=a.attribution(np.array([1.]),L,m,D);other=a.attribution(np.array([999.]),L,m,D)
    for x,y in zip(first,other):np.testing.assert_array_equal(x,y)
    wK,wL,k,l,d=first
    np.testing.assert_array_equal(wK,0.);np.testing.assert_array_equal(k,0.)
    np.testing.assert_array_equal(wL,m);np.testing.assert_allclose(l+d,6.08)


def test_all_nine_rules_and_linear_probability_weights(monkeypatch):
    raw=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-03']),'tp':pd.to_datetime(['2019-01-04']),'rv':[1.]})
    monkeypatch.setattr(a.a147.prev,'source',lambda period,h:raw)
    def forecast(p,h,n,events,prices):
        return {r:p.assign(M=2.,J=.16,**{f'H{n}_{r}':6+a.a147.WEIGHTS[r]*.16}) for r in a.a147.RULES[n]}
    monkeypatch.setattr(a.a147,'forecasts',forecast)
    p,values=a.reconstructed('synthetic',1,None,None,None)
    assert set(values)==set(a.RULES) and len(values)==9
    for n in (147,148,149):
        f50=values[f'H{n}_W50'][0];f75=values[f'H{n}_W75'][0];f100=values[f'H{n}_W100'][0]
        np.testing.assert_allclose(f75,(f50+f100)/2)
        np.testing.assert_allclose(values[f'H{n}_W50'][2],.08)


def test_unapproved_calendar_stops_before_manifest_or_results(monkeypatch):
    monkeypatch.setattr(a.a147,'APPROVED',False)
    monkeypatch.setattr(a,'manifest',lambda:pytest.fail('Read results before calendar clearance'))
    with pytest.raises(AssertionError):a.audit()
