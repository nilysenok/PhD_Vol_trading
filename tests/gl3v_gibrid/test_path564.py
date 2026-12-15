"""K567. Pure synthetic checks of the u-dated path features."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import path564 as p


def bars(r, day='2016-01-11', offset=0):
    stamp = pd.Timestamp(day)+pd.to_timedelta(600+offset+10*np.arange(len(r)+1),unit='m')
    return pd.DataFrame(dict(timestamp=stamp, close=2.**np.r_[0.,np.cumsum(r)]))


def raw(names, dates=('2016-01-11',)):
    return pd.MultiIndex.from_product([names,pd.to_datetime(dates)],
                                       names=['ticker','date']).to_frame(index=False)


def test_p5_odd_middle_exact_path_and_sign():
    x = raw(list('ABC'))
    a = [0,1,0,-1]
    b = [1,0,-1,0]
    mapping = {'A':bars(a+[3]+a),'B':bars(b+[0]+b),'C':bars(b+[-2]+b)}
    y = p.features(x,mapping).iloc[0]
    assert y[p.OK[5]] and y.circ_donors == 2/16 and y.circ_overlap == 1.
    assert y.circ_dot == y.circ_plus == y.circ_minus == 0.
    assert y.circ_time_i == pytest.approx(2/3) and y.circ_time_j == pytest.approx(1/3)
    def area(a,b):
        return sum(b[h]*a[k]-a[h]*b[k] for h,k in combinations(range(len(a)),2))/4
    assert y[p.X[5]] == area(a,b) > 0
    assert y[p.T[5]] == area(a,b[::-1])
    mapping['A']=bars(a+[-2]+a)
    np.testing.assert_array_equal(y,p.features(x,mapping).iloc[0])


def test_p5_reverse_only_common_slots():
    x=raw(list('ABC'))
    a=[1,-1,2,1,-1,-1,2]
    b=[1,0,1,2,-1,-1,1]
    mapping={'A':bars(a*2),'B':bars(b*2).drop([2,9]),'C':bars(b*2)}
    y=p.features(x,mapping).iloc[0]
    values=[]
    for keep in ([0,3,4,5,6],list(range(7))):
        i,j=(np.array(r,dtype=float)[keep] for r in (a,b))
        i-=i.mean();j-=j.mean()
        i/=sum(abs(i));j/=sum(abs(j));j=j[::-1]
        values.append(sum(j[h]*i[k]-i[h]*j[k] for h,k in combinations(range(len(i)),2)))
    assert y[p.T[5]]==pytest.approx(np.mean(values))
    assert y.circ_overlap==pytest.approx(6/7)


def test_p22_previous_personal_day_not_previous_market_day():
    days = pd.date_range('2016-01-11', periods=3)
    r = raw(list('ABC'),days)
    r = r[~((r.ticker=='A') & (r.date==days[1]))].iloc[::-1].reset_index(drop=True)
    data={name:pd.concat([bars(z,d) for z,d in zip(
        [[0,0,0,1],[0,0,0,0],[0,1,0,0] if name=='A' else [1,0,0,0]],days)])
        for name in 'ABC'}
    res=r.join(p.features(r,data)).set_index(['ticker','date'])
    now=res.loc[('A',days[2])]
    assert now[p.OK[22]] and now.edge_points==4 and now.edge_pairs==3
    assert now[p.X[22]]==now.edge_plus==1.
    assert now[p.T[22]]==0. and now.edge_dot==1.
    assert not res.loc[('A',days[0]),p.OK[22]]
    assert not res.loc[('B',days[2]),p.OK[22]]


def test_p22_excludes_gaps_but_normalizes_isolated_points():
    days = pd.date_range('2016-01-11', periods=2)
    r=raw(list('ABC'),days)
    mapping={n:pd.concat([bars([1]*7,d).drop(2) for d in days],ignore_index=True) for n in 'ABC'}
    mapping['A'].loc[8:,'close']*=2
    now=p.features(r,mapping).iloc[1]
    assert now[p.OK[22]] and now.edge_pairs==3 and now.edge_points==5
    mapping['A'].loc[8:,'close']/=2
    mapping['A'].loc[8:,'close']*=4
    changed=p.features(r,mapping).iloc[1]
    assert changed.edge_i2>now.edge_i2>0
    mapping['B']=mapping['B'].iloc[:-1]
    assert not p.features(r,mapping).iloc[1][p.OK[22]]


def test_binary_and_nontelescoping_p63():
    # Three positive signs -> L=1. Two positive, one zero -> L=1/3.
    # Two positive, one negative -> L=0. End pairs identical.
    x=raw(list('ABCD'))
    data={n:bars([1]*7) for n in 'ABCD'}
    data['D']=bars([-1,-1,1,-1,1,-1,-1])
    y=p.features(x,data).iloc[0]
    assert y[p.X[63]]==0. and y[p.OK[63]]
    data['D']=bars([-1,-1,1,0,-1,-1,-1])
    y=p.features(x,data).iloc[0]
    assert y.decay_linear==pytest.approx(0,abs=1e-15)
    assert y[p.X[63]]==pytest.approx(-2/45)
    assert y.decay_zeros==pytest.approx(3/45)
    data['A']=bars([-1,1,0,-1,1,0,1])
    cols=p.W[63]+[p.X[63],p.T[63],p.OK[63]]
    np.testing.assert_array_equal(y[cols],p.features(x,data).iloc[0][cols])


def test_triple_support_is_fixed_and_excludes_irregular_intervals():
    r=raw(list('ABCDE'))
    m={n:bars([1]*4) for n in 'ABCD'}
    m['E']=bars([-1]*4).drop(2)
    y=p.features(r,m).iloc[0]
    assert y.decay_triples==2 and y.decay_size==3/16 and y[p.T[63]]==1.
    m['D']=bars([1]*4,offset=60)
    assert not p.features(r,m).iloc[0][p.OK[63]]


def test_flat_constants_zero_energies_and_short_support():
    dates=pd.date_range('2016-01-11',periods=2)
    r=raw(list('ABCD'),dates)
    data={n:pd.concat([bars([0 if n=='A' else 1]*14,d) for d in dates]) for n in 'ABCD'}
    y=p.features(r,data).iloc[1]
    assert y.circ_flat_i==y.circ_flat_j==1. and y[p.X[5]]==0.
    assert not y[p.OK[22]] and np.isfinite(y).all()
    data={n:bars([0]*3) for n in 'ABCD'}
    assert p.features(r,data).eq(0.).all().all()


def test_irAO_both_roles_in_both_dates():
    dates=pd.date_range(p.BREAK, periods=2)
    r=raw(['A','B','C','IRAO'],dates)
    m={n:pd.concat([bars([1]*8,d) for d in dates]) for n in r.ticker.unique()}
    y=p.features(r,m)
    assert y.iloc[-2].eq(0).all() and not y.iloc[-1][p.OK[22]]
    assert not y.iloc[0][p.OK[63]] and y.iloc[0].circ_donors==2/16
    assert y.iloc[1].edge_donors==2/16 and y.iloc[1].circ_donors==3/16
    m['IRAO']=pd.concat([bars([-1]*8,dates[0]),bars([1]*8,dates[1])])
    pd.testing.assert_frame_equal(y,p.features(r,m),check_exact=True)


def test_prefix_exact_with_new_future_clocks_and_missing_bars():
    days=pd.date_range('2016-01-11',periods=3)
    names=list('ABCDE')
    r=raw(names,days)
    rng=np.random.default_rng(42)
    m={n:pd.concat([bars(rng.integers(-2,3,15),d,offset=120 if d==days[-1] else 0)
                    for d in days],ignore_index=True).drop([7,20] if n=='C' else [])
       for n in names}
    short=r[r.date<days[-1]].reset_index(drop=True)
    subset={n:df[df.timestamp<days[-1]] for n,df in m.items()}
    y=p.features(short,subset)
    for future in (True,False):
        if not future:
            for df in m.values():df.loc[df.timestamp>=days[-1],'close']=1.
        other=p.features(r,m).loc[r.date<days[-1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(y,other,check_exact=True)


def test_bad_keys_prices_and_timestamp_rejected():
    x=raw(list('ABC'))
    m={n:bars([1]*9) for n in 'ABC'}
    with pytest.raises(ValueError):p.features(pd.concat([x,x],ignore_index=True),m)
    with pytest.raises(ValueError):p.features(x,dict(A=m['A']))
    m['A'].loc[0,'close']=0.
    with pytest.raises(ValueError):p.features(x,m)
    m['A']=bars([1]*9)
    m['A'].loc[1,'timestamp']=m['A'].timestamp.iloc[0]
    with pytest.raises(ValueError):p.features(x,m)

    m['A']=bars([1]*9,offset=1)
    with pytest.raises(ValueError,match='off-grid'):p.features(x,m)
