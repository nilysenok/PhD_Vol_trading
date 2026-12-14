from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit327',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi327_329.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def raw():
    rows=[]
    for t,day in enumerate(pd.date_range('2020-01-01',periods=28)):
        for i,ticker in enumerate(a.UNIVERSE):
            value=2. if t>=22 and t%2==0 and i<9 else 1.
            rows.append(dict(ticker=ticker,date=day,rv=value,jump=value/2 if t==22 and i==16 else 0.))
    return pd.DataFrame(rows)


def test_previous22_complete_positive_dates_strict_median_and_extra_flag():
    p=raw();x=a.states(p,327);y=a.states(p,328);z=a.states(p,329)
    assert x.index[0]==pd.Timestamp('2020-01-24') and y.index[0]==z.index[0]==pd.Timestamp('2020-01-23')
    assert y.iloc[0,0]==2 and y.iloc[0,16]==1
    assert z.iloc[0,0]==3 and z.iloc[0,16]==1
    assert x.iloc[0,0]==1 and x.iloc[0,16]==0
    #A nonpositive single paper removes its whole session before rolling counts.
    p.loc[p.date.eq('2020-01-11')&p.ticker.eq(a.UNIVERSE[0]),'rv']=0.
    assert a.states(p,328).index[0]==pd.Timestamp('2020-01-24')


def test_market_laplace_and_personal_prior17_include_transition_into_d():
    states=np.array([[0,0],[2,3],[2,3]])
    P=a.probabilities(states)
    np.testing.assert_array_equal(P[0],np.full((2,4,4),.25))
    market=np.array([1.,1.,2.,2.])/6
    np.testing.assert_allclose(P[1,0,0],(np.array([0.,0.,1.,0.])+17*market)/18)
    np.testing.assert_allclose(P[1,1,0],(np.array([0.,0.,0.,1.])+17*market)/18)
    np.testing.assert_allclose(P[1,0,2],.25)
    np.testing.assert_allclose(P[2,1,2],np.array([1.,1.,2.,1.])/5)
    np.testing.assert_allclose(P.sum(axis=-1),1.)


def test_endpoint_probabilities_from_row_and_horizon_plus_one():
    P=np.array([[[1.,0,0,0],[0,0,0,1.],[0,1.,0,0],[0,0,0,1.]]])
    #State2 goes to1 on the first step, to3 on the required second step.
    np.testing.assert_array_equal(a.contrast(P,np.array([2]),1),[[1.,1.,1.]])
    np.testing.assert_array_equal(a.contrast(P,np.array([0]),22),[[0.,0.,0.]])
    uniform=np.full((1,4,4),.25)
    np.testing.assert_array_equal(a.contrast(uniform,np.array([3]),22),0.)


def test_strict_asof_warmup_and_source_state_and_no_actual_future_calendar():
    table=pd.DataFrame([[0,0],[2,3]],index=pd.to_datetime(['2020-01-23','2020-01-24']),columns=['A','B'])
    P=a.probabilities(table.to_numpy())
    q=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-23','2020-01-24','2020-01-25'])})
    x,date,now=a.features(q,table,P,1)
    assert np.isnat(date[0]) and now.tolist()==[-1,0,2]
    np.testing.assert_array_equal(x[:2],0.);assert abs(x[2]).max()>0
    q['tp']=pd.Timestamp('2099-01-01');y,date2,now2=a.features(q,table,P,1)
    np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(now,now2)
    assert pd.isna(date2[0]) and date2[2]==np.datetime64('2020-01-24')


def test_future_raw_deletion_and_mutation_do_not_change_past_matrices_or_features():
    p=raw();cut=pd.Timestamp('2020-01-26');changed=p.copy();changed.loc[changed.date.ge(cut),['rv','jump']]=np.nan
    q=pd.DataFrame({'ticker':[a.UNIVERSE[0]]*3,'date':pd.to_datetime(['2020-01-24','2020-01-25','2020-01-26'])})
    for n in (327,328,329):
        table=a.states(p,n);other=a.states(changed,n)
        X,date,now=a.features(q,table,a.probabilities(table.to_numpy()),5)
        Y,date2,now2=a.features(q,other,a.probabilities(other.to_numpy()),5)
        np.testing.assert_array_equal(X,Y);np.testing.assert_array_equal(now,now2)
        pd.testing.assert_index_equal(pd.DatetimeIndex(date),pd.DatetimeIndex(date2))


def test_long_horizon_memory_can_vanish_without_a_zeroing_rule():
    P=np.full((1,4,4),.2);P[:,np.arange(4),np.arange(4)]=.4
    short=a.contrast(P,np.array([3]),1);long=a.contrast(P,np.array([3]),22)
    assert np.max(abs(short))>1e-3 and np.max(abs(long))<1e-12


def test_channels_report_both_absolute_feature_and_absolute_product(monkeypatch):
    frame=pd.DataFrame({'x1':[-1.,1.],'x2':[-2.,0.],'x3':[.1,-.2],'b1':[2.,2.],'b2':[1.,3.],'b3':[-1.,-2.]})
    monkeypatch.setattr(a,'forecasts',lambda *args:{'P22':frame})
    stored=pd.DataFrame([dict(h=h,channel=f'x{j}',mean_x=v,mean_abs=w) for h in (1,5,22) for j,v,w in [(1,1.,2.),(2,1.,1.),(3,.15,.25)]])
    monkeypatch.setattr(a.pd,'read_csv',lambda *args,**kwargs:stored)
    a.channels(327)
