"""Saved projected fake tables only; genuine role-owned context vs full support."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c113_independent_metadata as OWN
import c113_metadata as AUTHOR
import c113_independent_support as FULL_OWN
import c113_support as FULL_AUTHOR
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_c113_support import basket
ROLES=(OWN,AUTHOR)


def project(data,prepare,cutoff):
    raw,native,common=[],[],[]
    for ticker,frame in sorted(data.items()):
        bounded=frame.loc[(frame.vremya>=pd.Timestamp('2014-01-01'))&(frame.vremya<cutoff)].copy()
        context=prepare(bounded,ticker)
        raw.append(bounded.assign(ticker=ticker)[['ticker','vremya','zapret_div']])
        s=context['standard'].copy()
        if 'source_ready' not in s:
            s['source_ready']=np.isfinite(s[['R3','A14','Vbar20','Wstd']]).all(axis=1)&(s.A14>0)&(s.Vbar20>0)
        native.append(s.assign(ticker=ticker)[['ticker','vremya','volume','source_ready']])
        days=context['days'].copy();days.index.name='den'
        if 'A20_defined' not in days:days['A20_defined']=days.native_history>=21
        if 'Q0_defined' not in days:days['Q0_defined']=days.native_history>=20
        common.append(days.reset_index().assign(ticker=ticker)[['ticker','den','A20','Q0','A20_defined','Q0_defined']])
    return tuple(pd.concat(parts,ignore_index=True) for parts in (raw,native,common))


@pytest.fixture(scope='module')
def tables():
    data=basket(periods=30)
    return project(data,FULL_OWN.prepare,pd.Timestamp('2015-01-01'))


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('cutoff',(pd.Timestamp('2015-01-01'),pd.Timestamp('2015-07-01')))
def test_genuine_projection_matches_full_own_and_author(strategy,cutoff):
    data=basket(strategy,periods=26)
    for full in (FULL_OWN,FULL_AUTHOR):
        frames=project(data,full.prepare,cutoff)
        expected=full.support(data,strategy,cutoff)
        assert OWN.metadata(*frames,strategy,cutoff)==expected
        assert AUTHOR.metadata(*frames,strategy,cutoff)==expected


@pytest.mark.parametrize('role',ROLES)
def test_tables_ticker_order_permutation(role,tables):
    expected=role.metadata(*tables,'S5',pd.Timestamp('2015-01-01'))
    altered=[pd.concat([p for _,p in reversed(list(t.groupby('ticker',sort=False)))],ignore_index=True) for t in tables]
    assert role.metadata(*altered,'S5',pd.Timestamp('2015-01-01'))==expected


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('kind',('native_middle','common_middle','raw_middle','wrong_A20_defined','wrong_Q0_defined',
    'volume_negative','volume_nan','volume_string','source_flag_int','raw_flag_int','defined_nan','undefined_inf',
    'negative_common','duplicate','native_clock','common_clock','extra_ohlc','future_row','foreign_ticker','reverse'))
def test_projected_mutants_rejected(role,tables,kind):
    raw,native,common=[t.copy(deep=True) for t in tables]
    if kind=='native_middle':native=native.drop(index=len(native)//2)
    elif kind=='common_middle':common=common.drop(index=len(common)//2)
    elif kind=='raw_middle':raw=raw.drop(index=len(raw)//2)
    elif kind in ('wrong_A20_defined','wrong_Q0_defined'):
        field=kind[6:];common.loc[21,field]=not common.loc[21,field]
    elif kind.startswith('volume_'):
        native['volume']=native.volume.astype(object)
        native.loc[0,'volume']={'volume_negative':-1.,'volume_nan':np.nan,'volume_string':'100'}[kind]
    elif kind=='source_flag_int':native['source_ready']=native.source_ready.astype(object);native.loc[0,'source_ready']=1
    elif kind=='raw_flag_int':raw['zapret_div']=raw.zapret_div.astype(object);raw.loc[0,'zapret_div']=1
    elif kind=='defined_nan':common.loc[21,'A20']=np.nan
    elif kind=='undefined_inf':common.loc[0,'A20']=np.inf
    elif kind=='negative_common':common.loc[0,'Q0']=-1.
    elif kind=='duplicate':native=pd.concat([native.iloc[:1],native],ignore_index=True)
    elif kind=='native_clock':native.loc[1,'vremya']+=pd.Timedelta(minutes=1)
    elif kind=='common_clock':common.loc[1,'den']+=pd.Timedelta(minutes=1)
    elif kind=='extra_ohlc':raw['close']=100.
    elif kind=='future_row':raw.loc[0,'vremya']=pd.Timestamp('2015-01-01')
    elif kind=='foreign_ticker':native.loc[0,'ticker']='OTHER'
    else:raw=raw.iloc[::-1]
    with pytest.raises((ValueError,TypeError)):role.metadata(raw,native,common,'S5',pd.Timestamp('2015-01-01'))


@pytest.mark.parametrize('role',ROLES)
def test_metadata_no_prepare_source_financial_calls(role,tables,monkeypatch):
    import c110_independent_source,c110_source,c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Forbidden source/financial recomputation')
    for module,name in ((c110_independent_source,'prepare'),(c110_source,'prepare'),
        (c107_independent_book,'assemble'),(c104_book,'assemble')):monkeypatch.setattr(module,name,forbidden)
    assert role.metadata(*tables,'S5',pd.Timestamp('2015-01-01'))['N']>0


@pytest.mark.parametrize('role',ROLES)
def test_metadata_zero_missing_fill_div_and_lastday_reasons(role):
    cutoff=pd.Timestamp('2015-01-01');data=basket(periods=24,start='2014-11-28')
    expected=FULL_OWN.support(data,'S5',cutoff)
    frames=project(data,FULL_OWN.prepare,cutoff)
    out=role.metadata(*frames,'S5',cutoff)
    assert out==expected and out['counts']['PURGED']==17 and out['counts']['OPEN']==17
    ticker,start,entry,*_=expected['selected'][0]
    data[ticker].loc[data[ticker].vremya==pd.Timestamp(entry),'volume']=0.
    assert role.metadata(*project(data,FULL_OWN.prepare,cutoff),'S5',cutoff)==FULL_OWN.support(data,'S5',cutoff)
    data[ticker].loc[data[ticker].vremya==pd.Timestamp(entry),'zapret_div']=True
    assert role.metadata(*project(data,FULL_OWN.prepare,cutoff),'S5',cutoff)['counts']['DIV']==1
    data[ticker].loc[data[ticker].vremya==pd.Timestamp(start),'volume']=0.
    assert role.metadata(*project(data,FULL_OWN.prepare,cutoff),'S5',cutoff)['counts']['ZERO']==1


@pytest.mark.parametrize('role',ROLES)
def test_only_weekend_raw_all_standard_missing_valid(role):
    data=basket(periods=1)
    for ticker,raw in data.items():raw['vremya']=raw.vremya+pd.Timedelta(days=3)
    cutoff=pd.Timestamp('2015-01-01')
    frames=project(data,FULL_OWN.prepare,cutoff)
    out=role.metadata(*frames,'S5',cutoff)
    assert out==FULL_OWN.support(data,'S5',cutoff)
    assert out['counts']=={'MISSING':261*17}


@pytest.mark.parametrize('role',ROLES)
def test_metadata_physical_minimum_1000_999(role):
    cutoff=pd.Timestamp('2015-01-01');data=basket()
    baseline=FULL_OWN.support(data,'S5',cutoff)
    for ticker,start,*_ in baseline['selected'][:156]:
        data[ticker].loc[data[ticker].vremya==pd.Timestamp(start),'volume']=0.
    out=role.metadata(*project(data,FULL_OWN.prepare,cutoff),'S5',cutoff)
    assert out['N']==1000 and out['status']=='VALID'
    ticker,start,*_=out['selected'][0]
    data[ticker].loc[data[ticker].vremya==pd.Timestamp(start),'volume']=0.
    out=role.metadata(*project(data,FULL_OWN.prepare,cutoff),'S5',cutoff)
    assert out['N']==999 and out['status']=='COLD'


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('value',(1,np.nan,'false'))
def test_common_flag_not_integer_string_or_nan(role,tables,value):
    raw,native,common=[x.copy(deep=True) for x in tables]
    common['A20_defined']=common.A20_defined.astype(object)
    common.loc[0,'A20_defined']=value
    with pytest.raises((ValueError,TypeError)):role.metadata(raw,native,common,'S5',pd.Timestamp('2015-01-01'))
