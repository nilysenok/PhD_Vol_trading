"""Generated prices only. No entry point to history or to S5-01 stored results."""
import io
from fractions import Fraction as Q

import numpy as np
import pandas as pd
import pytest

from capital05_money import WEIGHT
from candidate.liquidity import audit, rows
from r05_adapter import PAPERS, TRADE, assemble, bind
from s502.finance import _peer, calculate, check_path, compare_campaigns
from rank01.demo import witness

bind()
import c104_book as first
import c107_independent_book as second


def make(prices, state, *, dates=None, dividends=None, tickers=1):
    values = np.asarray(prices, dtype=float)
    n = len(state)
    times = (pd.DatetimeIndex(dates) if dates is not None else
             pd.date_range('2018-06-07 10:00', periods=n, freq='10min'))
    b = pd.DataFrame(dict(vremya=times, den=times.normalize(), open=values,
                          close=values, div=0. if dividends is None else dividends,
                          i_setki=np.arange(n)))
    market = dict(bumagi=PAPERS, bary={p:b.copy() for p in PAPERS},
                  setka=times, stavka=pd.Series(0.,index=times.normalize().unique()))
    binary = {p:np.array(state,float) if i<tickers else np.zeros(n)
              for i,p in enumerate(PAPERS)}
    orders = []
    for p in PAPERS[:tickers]:
        since = None
        for t,x in zip(times,state):
            if x and since is None:
                since = t
            elif not x and since is not None:
                orders.append((p,since,t))
                since = None
        if since is not None:
            orders.append((p,since,pd.NaT))
    return market,binary,pd.DataFrame(orders,columns=['ticker','entry','exit'])


def compare(args):
    m,b,q = args
    check_path(m,b,q)
    a = first.assemble(m,{p:v*WEIGHT for p,v in b.items()})
    z = _peer(m,b,WEIGHT)
    compare_campaigns(a,z)
    for k in ('dni','best5_reduced_days'):
        pd.testing.assert_frame_equal(a[k],z[k],check_exact=True)
    return a,z


@pytest.mark.parametrize('up,exit_price',[(101.,95.),(90.,104.)])
@pytest.mark.parametrize('direction',[-np.inf,None,np.inf])
def test_known_inversions(up,exit_price,direction):
    last = exit_price if direction is None else np.nextafter(exit_price,direction)
    a,b = compare(make([100,up,100,exit_price,100,100,last],[1,0,1,0,1,1,0]))
    if direction is None:
        assert a['trades'].rezultat.iat[1]==a['trades'].rezultat.iat[2]
        assert a['best5_selected'].trade_id.tolist()==[0 if up>100 else 1]
        _,prior,scaled_late = witness(up,exit_price)
        assert not prior['best5_ranking'].trade_id.equals(scaled_late['best5_ranking'].trade_id)
        with pytest.raises(ValueError):
            compare_campaigns(prior,scaled_late)


def test_one_day_both_fees():
    a,b = compare(make([100,100,100],[0,1,0]))
    for side in (a,b):
        d = side['dni'].iloc[0]
        t = side['trades'].iloc[0]
        assert d.komissiya == .0005 * (2*WEIGHT) and d.oborot==2*WEIGHT
        assert t.barov==1 and d.net==t.rezultat==-d.komissiya
        assert side['best5_reduced_days'].net.abs().sum()==0
        ledger=rows(side['trades'])
        assert ledger.after.iat[0]==float(Q(1999,2001)) and audit(side['trades'],ledger)['underfunded']==0


def test_cutoff_mark_no_sale():
    dates = ['2021-12-29 17:20','2021-12-29 17:30','2021-12-30 10:00']
    for side in compare(make([100,100,104],[0,1,1],dates=dates)):
        t = side['trades'].iloc[0]
        s = side['best5_selected'].iloc[0]
        assert pd.isna(t.vyhod) and pd.isna(t.cena_vyhoda)
        assert t.barov==2 and t.prichina=='otkryta'
        assert s.deduction_day==pd.Timestamp('2021-12-30')
        assert side['dni'].komissiya.sum()==WEIGHT*.0005
        assert t.rezultat==WEIGHT*np.log(104/100)-.0005*WEIGHT
        assert abs(side['best5_reduced_days'].net.sum())<1.e-16
        assert audit(side['trades'],rows(side['trades']))['zero']==1


def test_payout_and_parts():
    dates = ['2018-12-28 17:20','2019-01-03 10:00','2019-01-03 10:10','2019-01-03 10:20']
    for side in compare(make([100,101,105,98],[1,0,1,0],dates=dates,
                             dividends=[0,.03,0,0])):
        t = side['trades'].iloc[0]
        assert t.rezultat==(-.0005*WEIGHT)+((WEIGHT*np.log(101/100)+WEIGHT*.87*.03)-.0005*WEIGHT)
        assert side['best5_selected'].deduction_day.iat[0]==pd.Timestamp('2019-01-03')
        assert abs(side['dni'].net.sum()-side['trades'].rezultat.sum())<1.e-16
        assert abs(side['best5_reduced_days'].net.sum()-side['trades'].rezultat.iat[1])<1.e-16


@pytest.mark.parametrize('n',[1,3,7,23,24,31,32,33,45,75])
def test_equal_prices_ticker_tie_and_cutoffs(n):
    v=np.array([1.,0.])
    args = make(np.full(n,101.),np.resize(v,n),tickers=17)
    a,b = compare(args)
    assert a['best5_ranking'].ticker.iloc[:17].tolist()==list(PAPERS)
    cuts=compare_campaigns(a,b)['cuts']
    count=((n+1)//2)*17
    assert cuts=={k:max(1,round(count*(k/100.))) for k in [1,5,10]}


def test_full_unit_size_peer():
    m,b,q=make([100,101,100,95,100,100,95],[1,0,1,0,1,1,0],tickers=17)
    check_path(m,b,q)
    base=second.assemble(m,b)
    peer=_peer(m,b,1.)
    for k,v in peer.items():
        pd.testing.assert_frame_equal(v,base['ledger' if k=='transitions' else k],check_exact=True)
    with pytest.raises(ValueError,match='binary'):
        second.assemble(m,{k:v*WEIGHT for k,v in b.items()})


def test_no_campaign():
    a,b=compare(make([100,100],[0,0]))
    assert compare_campaigns(a,b)==dict(n=0,cuts={1:0,5:0,10:0})


@pytest.mark.parametrize('mutate',['weight','negative','nan','length','missing','clock','start',
                                    'exit','duplicate','unannounced','price','warmup'])
def test_guard(mutate):
    m,b,q=make([100,100,101,101],[0,1,0,0])
    p=PAPERS[0]
    if mutate in ('weight','negative','nan'):
        b[p][1]={'weight':WEIGHT,'negative':-1.,'nan':np.nan}[mutate]
    elif mutate=='length': b[p]=b[p][1:]
    elif mutate=='missing': b.pop(PAPERS[-1])
    elif mutate=='clock': m['bary'][p].loc[0,'vremya']=m['bary'][p].vremya.iat[1]
    elif mutate=='start': q.loc[0,'entry']-=pd.Timedelta(minutes=1)
    elif mutate=='exit': q.loc[0,'exit']=pd.NaT
    elif mutate=='duplicate': q=pd.concat([q,q],ignore_index=True)
    elif mutate=='unannounced': b[PAPERS[1]][-1]=1.
    elif mutate=='price': m['bary'][p].loc[2,'close']=0.
    elif mutate=='warmup':
        dates=pd.date_range(TRADE-pd.Timedelta(hours=1),periods=4,freq='10min')
        m['bary'][p]['vremya'],m['bary'][p]['den']=dates,dates.normalize()
    with pytest.raises(ValueError):
        check_path(m,b,q)


@pytest.mark.parametrize('field',['sum','key','rank','count','membership','date','precision'])
def test_negative_replay(field):
    a,b=compare(make([100,108,100,101],[1,0,1,0]))
    if field=='sum':
        for k in ('trades','best5_ranking','best5_selected'):
            b[k].loc[0,'rezultat']=np.nextafter(b[k].rezultat.iat[0],np.inf)
    elif field=='key': b['trades'].loc[1,'vhod']=b['trades'].vhod.iat[0]
    elif field=='rank': b['best5_ranking'].loc[0,'rank']=2
    elif field=='count': b['best5_ranking'].loc[0,'barov']=2
    elif field=='membership': b['best5_ranking']['removed']=True
    elif field=='date': b['best5_selected'].loc[0,'deduction_day']+=pd.Timedelta(days=1)
    elif field=='precision': b['trades']['rezultat']=b['trades'].rezultat.astype('float32')
    with pytest.raises(ValueError):
        compare_campaigns(a,b)


def whole(role):
    from capital05_panel import panel
    market=assemble(panel())[0]
    v,q={},[]
    for p in PAPERS:
        axis=pd.DatetimeIndex(market['bary'][p].vremya)
        starts=axis[(axis>=TRADE)&(axis.hour==11)&(axis.minute==0)]
        stops=axis[(axis>=TRADE)&(axis.hour==12)&(axis.minute==0)]
        if role=='author':
            v[p]=((axis>=TRADE)&(axis.hour==11)).astype(float)
        else:
            vector=np.zeros(len(axis))
            for a,b in zip(starts,stops):
                vector[axis.get_loc(a):axis.get_loc(b)]=1.
            v[p]=vector
        q.extend((p,i,j) for i,j in zip(starts,stops))
    fills=pd.DataFrame(q,columns=['ticker','entry','exit'])
    tables,stats=calculate(market,role,v,fills)
    assert len(tables['positions'])==49555
    tables['cash']=rows(tables['trades'])
    audit(tables['trades'],tables['cash'])
    # Serialize both roles independently and compare only after restoring.
    return {k:pd.read_parquet(io.BytesIO(f.to_parquet(index=False))) for k,f in tables.items()},stats


def test_replay_full_panel():
    from capital05_audit import compare_books
    a,b=whole('author'),whole('independent')
    summary=compare_campaigns(a[0],b[0])
    assert summary['n']>0 and summary['n']%17==0
    assert summary['cuts'][5]==a[1]['removed_best5']==b[1]['removed_best5']
    assert compare_books(a,b)<=2.e-12
    print('full 17 synthetic, independent arithmetic verified',summary)


@pytest.mark.parametrize('point',[1,5,10])
def test_cutoff_swap(point):
    a,b=compare(make([105,100]*50,[1,0]*50))
    r=b['best5_ranking']
    key=r.trade_id.iloc[point].item()
    other=r.trade_id.iloc[point-1].item()
    b['trades'].loc[key,'rezultat']=np.nextafter(b['trades'].rezultat.iat[other],np.inf)
    b.update(second.best5_tables(b['dni'],b['trades']))
    assert list(b['best5_ranking'].trade_id[:point])!=list(a['best5_ranking'].trade_id[:point])
    with pytest.raises(ValueError):
        compare_campaigns(a,b)
