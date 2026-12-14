from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit330',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi330_332.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def test_direct_horizon_pairs_end_at_d_and_all_overlaps_are_counted():
    states=np.array([[0,0],[1,1],[2,3],[3,2]])
    P=a.probabilities(states,1)
    np.testing.assert_array_equal(P[:2],np.full((2,2,4,4),.25))
    prior=np.array([1.,1.,2.,2.])/6
    np.testing.assert_allclose(P[2,0,0],(np.array([0.,0.,1.,0.])+17*prior)/18)
    np.testing.assert_allclose(P[3,0,1],(np.array([0.,0.,0.,1.])+17*prior)/18)
    np.testing.assert_allclose(P.sum(axis=-1),1.)


def test_h22_uses_distance23_not_neighbor_transitions_or_power():
    s=np.zeros((25,2),dtype=int);s[1]=1;s[23]=[2,3];s[24]=[3,2]
    P=a.probabilities(s,22)
    np.testing.assert_array_equal(P[:23],np.full((23,2,4,4),.25))
    assert P[23,0,0,2]>.25 and P[24,0,1,3]>.25
    matrix=np.array([[[1.,0,0,0],[0,0,0,1.],[0,1.,0,0],[0,0,0,1.]]])
    np.testing.assert_array_equal(a.contrast(matrix,np.array([2])),[[0.,1.,0.]])
    np.testing.assert_array_equal(a.old.contrast(matrix,np.array([2]),1),[[1.,1.,1.]])


def test_strict_source_date_and_future_state_mutation():
    dates=pd.date_range('2020-01-01',periods=30);values=np.tile((np.arange(30)%4)[:,None],(1,2))
    table=pd.DataFrame(values,index=dates,columns=['A','B']);other=table.copy();other.loc[other.index>=pd.Timestamp('2020-01-26')]=3
    query=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-24','2020-01-25','2020-01-26'])})
    for h in (1,5,22):
        x,date,now=a.features(query,table,a.probabilities(table.to_numpy(),h))
        y,date2,now2=a.features(query,other,a.probabilities(other.to_numpy(),h))
        np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(now,now2);pd.testing.assert_index_equal(pd.DatetimeIndex(date),pd.DatetimeIndex(date2))
    cold=pd.DataFrame({'ticker':['A'],'date':[dates[0]]})
    x,date,now=a.features(cold,table,a.probabilities(table.to_numpy(),22));np.testing.assert_array_equal(x,0.)
    assert np.isnat(date[0]) and now[0]==-1


def test_channels_both_use_absolute_values_on_all_horizons(monkeypatch):
    frame=pd.DataFrame({'x1':[-1.,1.],'x2':[-2.,0.],'x3':[.1,-.2],'b1':[2.,2.],'b2':[1.,3.],'b3':[-1.,-2.]})
    monkeypatch.setattr(a,'forecasts',lambda *args:{'P22':frame})
    expected=pd.DataFrame([dict(h=h,channel=f'x{j}',mean_x=v,mean_abs=w) for h in (1,5,22) for j,v,w in [(1,1.,2.),(2,1.,1.),(3,.15,.25)]])
    monkeypatch.setattr(a.pd,'read_csv',lambda *args,**kwargs:expected)
    a.channels(330)
