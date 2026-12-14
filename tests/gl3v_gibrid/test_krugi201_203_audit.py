from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit201',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi201_203.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def wide():
    index=pd.MultiIndex.from_product([['A'],pd.date_range('2020-01-01',periods=70)],names=['ticker','tp'])
    v=np.arange(70.)/100
    return pd.DataFrame({'z1':v,'z5':2*v,'z22':3*v},index=index)


def test_exact_nonoverlapping_age_blocks_and_strict_maturity():
    history=wide();query=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-31')]})
    x=a.lagged_coordinates(query,history,201)[0]
    v=np.arange(70.)/100
    np.testing.assert_allclose(x,[v[25:30].mean(),(2*v[8:25]).mean(),(3*v[:8]).mean()])
    xx=a.lagged_coordinates(query,history,202)[0]
    np.testing.assert_allclose(xx,[-v[25:30].mean(),-v[8:25].mean(),(-2*v[:8]).mean()])
    empty=query.copy();empty['date']=pd.Timestamp('2020-01-01')
    np.testing.assert_array_equal(a.lagged_coordinates(empty,history,201),np.zeros((1,3)))


def test_missing_dates_keep_union_rank_not_backfilled_by_older_observations():
    history=wide();last=history.index[-1];history.loc[last,'z5']=np.nan
    query=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-03-11')]})
    value=a.lagged_coordinates(query,history,203)[0,0]
    v=np.arange(70.)/100
    np.testing.assert_allclose(value,v[65:69].mean())
    assert not np.isclose(value,v[64:69].mean())
    #No overlap components:202 skips the date rather than filling either component.
    history.loc[('A',pd.Timestamp('2020-03-09')),'z1']=np.nan
    value=a.lagged_coordinates(query,history,202)[0,0]
    expected=np.nanmean((history.z1-history.z5).to_numpy()[-5:])
    np.testing.assert_allclose(value,expected)


def test_fact_consistency_and_outer_union():
    first=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-01','2020-01-02']),'rv':[1.,2.],'F':[1.,1.]})
    frames={1:first,5:first.iloc[:1].copy(),22:first.iloc[1:].copy()}
    result=a.union_from_frames(frames)
    assert len(result)==2 and np.isnan(result.z5.iloc[1]) and np.isnan(result.z22.iloc[0])
    frames[5].loc[frames[5].index[0],'rv']=3
    with pytest.raises(AssertionError):a.union_from_frames(frames)


def test_future_and_simultaneous_coordinates_do_not_change_today():
    history=wide();query=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-31')]})
    changed=history.copy();changed.loc[changed.index.get_level_values('tp')>=query.date.iloc[0],:]=1e6
    for n in (201,202,203):
        np.testing.assert_array_equal(a.lagged_coordinates(query,history,n),a.lagged_coordinates(query,changed,n))
