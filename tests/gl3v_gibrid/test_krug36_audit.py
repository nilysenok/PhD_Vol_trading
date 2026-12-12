"""Frozen two-HAR hybrid: known mixtures and validation isolation."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import krug36_core as author
spec=importlib.util.spec_from_file_location('audit36',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug36.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_known_mixtures():
    p=pd.DataFrame({'A':[1.,4.],'B':[9.,4.]})
    for rule,expected in [('U',[5.,4.]),('L',[3.,4.]),('G',[1.8,4.])]:
        np.testing.assert_allclose(author.predict(p,rule),expected,rtol=0,atol=1e-14)


def test_frozen_validation_selection_independent():
    choice,table=author.select();winner,sums,independent=audit.selection()
    assert choice['rule']==winner
    np.testing.assert_allclose(table.m17,independent.m17,atol=1e-14)
    assert table.max_tp.le('2018-12-31').all()
    assert table.groupby('h').n.first().to_dict()=={1:4301,5:4233,22:3944}


def test_future_validation_and_test_rows_excluded(monkeypatch):
    dates=pd.to_datetime(['2018-06-01','2018-12-31','2019-01-03'])
    p=pd.DataFrame({'ticker':['A']*3,'date':dates,'tp':pd.to_datetime(['2018-06-02','2019-01-04','2019-01-04']),
                    'rol':['val2018','val2018','test2019'],'rv':[1.,1e12,1e12],'A':[1.,2.,3.],'B':[1.,3.,5.]})
    p=pd.concat([p.assign(ticker=str(i)) for i in range(17)],ignore_index=True)
    monkeypatch.setattr(author,'load',lambda period,h:(p.copy(),[]))
    choice,table=author.select()
    assert choice['rule']=='U'
    assert table.n.eq(17).all()
    assert table.max_tp.eq('2018-06-02').all()
    assert table.m17.eq(0).all()
