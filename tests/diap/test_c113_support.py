"""C113 generated support qualification only: no market file, label money or fit."""
from pathlib import Path
import sys
import importlib
import numpy as np
import pandas as pd
import pytest

BASE=Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0,str(BASE))
import c113_independent_support as OWN
import c113_support as AUTHOR
ROLES=(OWN,AUTHOR)


def basket(strategy='S5',periods=90,start='2014-01-01'):
    dates=pd.bdate_range(start,periods=periods);result={}
    for i,ticker in enumerate(OWN.TICKERS):
        rows=[]
        for day in dates:
            clock=OWN.slot(strategy,i,day)
            stamps=sorted({day+pd.Timedelta(minutes=m) for m in (600,610,630)}|{clock,clock+pd.Timedelta(minutes=10)})
            rows.extend(dict(vremya=t,open=100.,high=101.,low=99.,close=100.,volume=100.,div=0.,zapret_div=False) for t in stamps)
        result[ticker]=pd.DataFrame(rows)
    return result


def empty_basket():
    return {t:pd.DataFrame(columns=OWN.FIELDS) for t in OWN.TICKERS}


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_slot_known_epoch_windows_and_no_market_dependency(strategy):
    k=41 if strategy=='S5' else 36
    for i in range(17):
        day=pd.Timestamp('2020-02-28')
        expected=day+pd.Timedelta(minutes=660+10*((737483+i)%k))
        assert OWN.slot(strategy,i,day)==AUTHOR.slot(strategy,i,day)==expected
    assert OWN.slot('S5',16,pd.Timestamp('2020-02-28'))==pd.Timestamp('2020-02-28 16:20')
    assert OWN.slot('S6',16,pd.Timestamp('2020-02-28'))==pd.Timestamp('2020-02-28 11:30')


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('args',(('bad',0,pd.Timestamp('2014-01-01')),('S5',True,pd.Timestamp('2014-01-01')),
    ('S5',17,pd.Timestamp('2014-01-01')),('S5',0,pd.Timestamp('2014-01-04')),('S5',0,pd.Timestamp('2014-01-01 01:00'))))
def test_slot_invalid_inputs(role,args):
    with pytest.raises(ValueError):role.slot(*args)


@pytest.mark.parametrize('role',ROLES)
def test_empty_prefix_all_planned_weekdays_missing(role):
    out=role.support(empty_basket(),'S5',pd.Timestamp('2015-01-01'))
    assert out['counts']=={'MISSING':261*17} and out['N']==0 and out['status']=='COLD'
    assert out['selected']==[] and out['tickers']==list(OWN.TICKERS)


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_genuine_independent_positive_support_and_order(strategy):
    data=basket(strategy)
    a=AUTHOR.support(data,strategy,pd.Timestamp('2015-01-01'))
    b=OWN.support(dict(reversed(list(data.items()))),strategy,pd.Timestamp('2015-01-01'))
    assert a==b
    assert a['N']==1156 and a['status']=='VALID'
    assert sum(a['counts'].values())==261*17
    assert all(len(row)==5 and all(type(v) is str for v in row) for row in a['selected'])
    assert a['selected']==sorted(a['selected'],key=lambda r:(r[1],r[0]))
    assert a['counts']['OPEN']==17 and a['counts']['WARMUP']==21*17


@pytest.mark.parametrize('role',ROLES)
def test_support_minimum_999_1000_no_clones(role):
    data=basket();baseline=role.support(data,'S5',pd.Timestamp('2015-01-01'))
    for ticker,start,*_ in baseline['selected'][:156]:
        data[ticker].loc[data[ticker].vremya==pd.Timestamp(start),'volume']=0.
    result=role.support(data,'S5',pd.Timestamp('2015-01-01'))
    assert result['N']==1000 and result['status']=='VALID'
    ticker,start,*_=result['selected'][0]
    data[ticker].loc[data[ticker].vremya==pd.Timestamp(start),'volume']=0.
    result=role.support(data,'S5',pd.Timestamp('2015-01-01'))
    assert result['N']==999 and result['status']=='COLD'


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('key,value',(('volume',-1.),('volume',np.nan),('volume',np.inf),
    ('open',0.),('close',np.nan),('div',np.inf),('zapret_div',1)))
def test_defined_bad_before_warmup_and_zero(role,key,value):
    data=basket(periods=1)
    data['AFLT'].loc[0,'volume']=0.
    if key=='zapret_div':data['AFLT'][key]=data['AFLT'][key].astype(object)
    data['AFLT'].loc[0,key]=value
    with pytest.raises((ValueError,TypeError)):role.support(data,'S5',pd.Timestamp('2015-01-01'))


@pytest.mark.parametrize('role',ROLES)
def test_future_values_ignored_before_numeric_conversion(role):
    data=basket(periods=25);cutoff=pd.Timestamp('2015-01-01')
    expected=role.support(data,'S5',cutoff)
    future=dict(vremya=pd.Timestamp('2015-01-01'),open='bad',high=None,low=np.inf,
        close=-1.,volume='future junk',div='junk',zapret_div='junk')
    for ticker,raw in data.items():data[ticker]=pd.concat([raw,pd.DataFrame([future])],ignore_index=True)
    assert role.support(data,'S5',cutoff)==expected


@pytest.mark.parametrize('role',ROLES)
def test_fill_volume_zero_and_div_cancel(role):
    data=basket(periods=24);cutoff=pd.Timestamp('2015-01-01')
    out=role.support(data,'S5',cutoff);ticker,start,entry,*_=out['selected'][0]
    raw=data[ticker];raw.loc[raw.vremya==pd.Timestamp(entry),'volume']=0.
    assert role.support(data,'S5',cutoff)['N']==out['N']
    raw.loc[raw.vremya==pd.Timestamp(entry),'zapret_div']=True
    result=role.support(data,'S5',cutoff)
    assert result['N']==out['N']-1 and result['counts']['DIV']==1


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('cutoff',(pd.Timestamp('2015-01-02'),pd.Timestamp('2014-07-01'),pd.Timestamp('2015-01-01 00:01'),pd.Timestamp('2015-01-01',tz='UTC')))
def test_invalid_cutoff(role,cutoff):
    with pytest.raises(ValueError):role.support(empty_basket(),'S5',cutoff)


@pytest.mark.parametrize('role',ROLES)
def test_last_exit_day_purged_not_closed_before_cutoff(role):
    out=role.support(basket(periods=24,start='2014-11-28'),'S5',pd.Timestamp('2015-01-01'))
    assert out['counts']['PURGED']==17 and out['counts']['OPEN']==17 and out['N']==17
    assert all(pd.Timestamp(row[4])<pd.Timestamp('2015-01-01') for row in out['selected'])


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('strategy',('S5','S6'))
def test_weekend_deadline_is_next_monday_not_future_session(role,strategy):
    data=basket(strategy,periods=26)
    result=role.support(data,strategy,pd.Timestamp('2015-01-01'))
    friday=next(row for row in result['selected'] if pd.Timestamp(row[1]).weekday()==4)
    assert pd.Timestamp(friday[3]).weekday()==0
    assert pd.Timestamp(friday[3])-pd.Timestamp(friday[2]).normalize()>=pd.Timedelta(days=3)
    assert pd.Timestamp(friday[3]).strftime('%H:%M')==('10:30' if strategy=='S5' else '10:10')
    ticker=friday[0];raw=data[ticker];exit_date=pd.Timestamp(friday[3]).normalize()
    raw=raw.loc[~((raw.vremya.dt.normalize()==exit_date)&(raw.vremya.dt.hour<11))]
    data[ticker]=raw
    changed=role.support(data,strategy,pd.Timestamp('2015-01-01'))
    altered=next(row for row in changed['selected'] if row[:2]==friday[:2])
    assert pd.Timestamp(altered[3]).hour>=11


@pytest.mark.parametrize('role',ROLES)
def test_missing_slot_unfilled_without_replacement(role):
    data=basket(periods=24);cutoff=pd.Timestamp('2015-01-01')
    original=role.support(data,'S5',cutoff)
    ticker,start,*_=original['selected'][0];clock=pd.Timestamp(start)
    raw=data[ticker];data[ticker]=raw.loc[raw.vremya<clock+pd.Timedelta(minutes=1)]
    result=role.support(data,'S5',cutoff)
    assert result['counts']['UNFILLED']==1
    assert not any(row[:2]==[ticker,start] for row in result['selected'])
    data[ticker]=raw.loc[raw.vremya!=clock]
    result=role.support(data,'S5',cutoff)
    assert result['counts']['MISSING']==original['counts']['MISSING']+1


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('duplicate','unordered','overlap','foreign_ticker','missing_ticker','tz'))
def test_prefix_identity_time_and_basket_errors(role,kind):
    data=basket(periods=2)
    raw=data['AFLT']
    if kind=='duplicate':data['AFLT']=pd.concat([raw.iloc[:1],raw],ignore_index=True)
    elif kind=='unordered':data['AFLT']=raw.iloc[::-1]
    elif kind=='overlap':data['AFLT'].loc[1,'vremya']=raw.vremya.iloc[0]+pd.Timedelta(minutes=1)
    elif kind=='foreign_ticker':data['OTHER']=data.pop('AFLT')
    elif kind=='missing_ticker':data.pop('AFLT')
    else:data['AFLT']['vremya']=data['AFLT'].vremya.dt.tz_localize('Europe/Moscow')
    with pytest.raises((ValueError,TypeError)):role.support(data,'S5',pd.Timestamp('2015-01-01'))


@pytest.mark.parametrize('strategy',('S5','S6'))
def test_empty_after_strict_2014_prefix_does_not_prepare(monkeypatch,strategy):
    data=basket(strategy,periods=1,start='2013-12-30')
    def forbidden(*args,**kwargs):raise AssertionError('No eligible rows to prepare')
    monkeypatch.setattr(OWN,'prepare',forbidden)
    result=OWN.support(data,strategy,pd.Timestamp('2015-01-01'))
    assert result['counts']=={'MISSING':261*17}


def test_independent_has_no_author_support_or_prepare_calls(monkeypatch):
    import c110_source
    def forbidden(*args,**kwargs):raise AssertionError('author function used by own support')
    monkeypatch.setattr(AUTHOR,'support',forbidden)
    monkeypatch.setattr(c110_source,'prepare',forbidden)
    result=OWN.support(basket(periods=24),'S5',pd.Timestamp('2015-01-01'))
    assert result['N']>0
