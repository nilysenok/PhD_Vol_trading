from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit144',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi144_146.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','B','C'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-03']),
        'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
        'M':[1.,1.,1.],'L':[1.,1.,1.],'D':[1.,1.,1.],'rv':[4.,8.,1.]})


def test_state_boundaries_on_full_paper_grid():
    index=pd.MultiIndex.from_product([list(range(17)),pd.date_range('2020-01-01',periods=3)],names=['ticker','date'])
    z=pd.Series(0.,index=index)
    for day,count in enumerate((1,3,6)):
        for ticker in range(count):z.loc[(ticker,pd.Timestamp('2020-01-01')+pd.Timedelta(days=day))]=np.log(2)
    result=a.states(z)
    for day,category,count in [(0,1,1),(1,2,3),(2,3,6)]:
        x=result.xs(pd.Timestamp('2020-01-01')+pd.Timedelta(days=day),level='date')
        assert x.eq(category).sum()==count and x.eq(0).sum()==17-count


def test_strict_maturity_and_exact_pseudocounts():
    history=sample();query=history.iloc[[0]].copy();query['date']=pd.Timestamp('2020-01-04')
    G,C=a.calibrate(history,query,[1,2,1],[1]);expectedG=172/171
    np.testing.assert_allclose(G,[expectedG]);np.testing.assert_allclose(C,[(170*expectedG+2)/171])
    altered=history.copy();altered.loc[altered.tp.ge(query.date.iloc[0]),'rv']*=1e6
    future=a.calibrate(altered,query,[1,2,1],[1])
    np.testing.assert_array_equal(G,future[0]);np.testing.assert_array_equal(C,future[1])
    query['date']=pd.Timestamp('2020-01-03')
    G,C=a.calibrate(history,query,[1,2,1],[1]);np.testing.assert_array_equal(G,[1.]);np.testing.assert_array_equal(C,[1.])


def test_unobserved_state_is_neutral_relative_to_global():
    history=sample();query=history.iloc[[0]].copy();query['date']=pd.Timestamp('2020-01-06')
    G,C=a.calibrate(history,query,[1,2,1],[3]);np.testing.assert_array_equal(C,G)


def test_future_bar_indicator_changes_do_not_change_past_state():
    index=pd.MultiIndex.from_product([list(range(17)),pd.date_range('2020-01-01',periods=8)],names=['ticker','date'])
    J=pd.Series(1.,index=index);J.loc[(0,pd.Timestamp('2020-01-04'))]=4.
    mutated=J.copy();mask=mutated.index.get_level_values('date')>pd.Timestamp('2020-01-04');mutated.loc[mask]*=1000
    before=a.states(a.old.centered(J,2));after=a.states(a.old.centered(mutated,2))
    keep=before.index.get_level_values('date')<=pd.Timestamp('2020-01-04')
    pd.testing.assert_series_equal(before.loc[keep],after.loc[keep])
