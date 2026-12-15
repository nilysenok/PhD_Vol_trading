"""K568. Synthetic personal grids and direct paired-order comparisons."""
from itertools import product
from math import ceil, sqrt
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import match565 as m


def fixture(n=24, start='2016-01-11', name='A'):
    dates = pd.date_range(start,periods=n)
    raw = pd.DataFrame(dict(ticker=name,date=dates))
    stamp = dates.repeat(51)+pd.to_timedelta(600+10*np.tile(np.arange(51),n),unit='m')
    bars = pd.DataFrame(dict(timestamp=stamp,open=1.,high=2.,low=.5,close=1.,volume=8.))
    return raw, bars


def direct(e,u,hist_e,hist_u):
    good = [i for i,v in enumerate(hist_u) if v>0]
    def rank(x):
        return sum((1. if hist_e[i]<x else .5 if hist_e[i]==x else 0.) for i in good)
    n=len(good)
    dist=[abs(rank(hist_e[i])-rank(e)) for i in good]
    bound=sorted(dist)[ceil(sqrt(n))-1]
    sel=[k for k,d in enumerate(dist) if d<=bound]
    signs=[np.sign(hist_u[i]-u) for i in good]
    return (n/22,rank(e)/n,np.mean(signs),np.mean([signs[k] for k in sel]),
            np.mean([signs[(k+1)%n] for k in sel]))


def test_ranks_boundary_ties_chronological_shift_and_holes():
    rng=np.random.default_rng(42)
    hist_e=rng.integers(0,7,(120,22))
    hist_u=rng.integers(1,7,(120,22))
    for k,row in enumerate(hist_u):
        row[rng.choice(22,k%12,replace=False)]=0
    e=rng.integers(0,8,120)
    u=rng.integers(1,7,120)
    got=np.stack(m._match(e,u,hist_e,hist_u),axis=1)
    expected=[direct(*x) for x in zip(e,u,hist_e,hist_u)]
    np.testing.assert_array_equal(got,expected)


def test_tied_boundary_includes_all_and_uses_wrap():
    # 11 historical points. Closest three are tied at 0, the next two tied at 1.
    e=np.r_[0,0,1,1,2,2,2,2,2,2,0]
    u=np.r_[1,1,1,1,3,3,3,3,3,3,1]
    v=np.zeros((1,22))
    a,b=v.copy(),v.copy()
    a[0,1::2]=e;b[0,1::2]=u
    n,rank,w,x,alt=m._match(np.array([0]),np.array([2]),a,b)
    assert n[0]==.5 and rank[0]==1.5/11 and w[0]==1/11
    assert x[0]==-1 and alt[0]==-3/5


def test_previous_eleven_and_flat_slots_kept():
    r,b=fixture(12)
    z=m.features(r,{'A':b})
    assert z.iloc[:-1].eq(0).all().all()
    y=z.iloc[-1]
    assert y.match_flat==y.match_m==y.triple_count==1
    assert y.match_rank==y.match_n==.5 and y.match_sign==0
    assert y[m.OK[5]] and not y[m.OK[22]] and y[m.OK[63]]
    assert all(y[f]==0 for f in [*m.X.values(),*m.T.values()])


def test_grid_threshold_no_compression_and_empty_history():
    r,b=fixture(25)
    b.loc[(b.index//51>=2)&(b.index//51<14),'volume']=0
    # The last 22 positions at date 24 contain just 10 valid days.
    assert not m.features(r,{'A':b}).iloc[-1][m.OK[5]]
    b=b[b.volume>0].copy()
    assert not m.features(r,{'A':b}).iloc[-1][m.OK[5]]
    assert m.features(r,{'A':b.iloc[:0]}).eq(0).all().all()


def test_support_no_triples_and_no_directional_pairs():
    r,b=fixture()
    slots=b.index%51
    b.loc[(slots%2==1)|(slots>=48),'volume']=0
    b.loc[slots==4,'close']=2
    z=m.features(r,{'A':b}).iloc[-1]
    assert z[m.OK[5]] and not z[m.OK[63]] and not z[m.OK[22]]
    b.loc[slots==4,'volume']=0
    assert m.features(r,{'A':b}).iloc[-1].eq(0).all()


def test_pair_and_recovery_with_direct_enumeration():
    q=np.arange(51)
    good=q<28
    a=np.where(good,(q%5)/4,0.) # a=.5 belongs to the lower class
    body=np.where(q%4==0,-2.,np.where(q%3==0,0.,1.))
    n=good*1.
    w,x,t=[np.where(good,v,0.) for v in (a-.3,np.sin(q),np.cos(q))]
    out=m._daily(*(v[None,:] for v in (body,n,a,w,x,t)))
    y=dict(zip(m.COLUMNS,out[0]))
    pairs=[(i,j) for i,j in product(q[good],repeat=2)
           if body[i]<0<body[j] and (a[i]>.5)==(a[j]>.5)]
    assert y['pair_count']==len(pairs)/28**2
    assert y['pair_negative_energy']==sum(body[good & (body<0)]**2)/sum(body[good]**2)
    for v,col in [(x,m.X[22]),(w,'pair_raw'),(t,m.T[22])]:
        assert y[col]==pytest.approx(np.mean([v[i]-v[j] for i,j in pairs]),abs=1e-14)
    for v,col in [(x,m.X[63]),(w,'triple_raw'),(t,m.T[63]),(a,'triple_rank')]:
        assert y[col]==pytest.approx(np.mean([max(v[i],0)*(v[i+1]-v[i+2])
                                              for i in range(26)]),abs=1e-14)


def test_turnover_equals_close_times_volume_and_unit_shift():
    r,b=fixture(12)
    b.loc[b.index//51==11,'close']=.5
    y=m.features(r,{'A':b})
    assert y.iloc[-1][m.X[5]]==1
    b.volume*=16
    pd.testing.assert_frame_equal(y,m.features(r,{'A':b}),check_exact=True)
    b.loc[b.index//51==11,'volume']*=4
    assert m.features(r,{'A':b}).iloc[-1][m.X[5]]==-1


def test_irAO_reset_does_not_depend_on_break_having_a_bar_or_row():
    r,b=fixture(29,'2015-01-05','IRAO')
    x=m.features(r,{'IRAO':b})
    assert x.iloc[14][m.OK[5]] and not x.iloc[15:27][m.OK[5]].any() and x.iloc[27][m.OK[5]]
    b=b[b.timestamp.dt.normalize()!=m.BREAK]
    r=r[r.date!=m.BREAK].reset_index(drop=True)
    pd.testing.assert_frame_equal(x.drop(15).reset_index(drop=True),m.features(r,{'IRAO':b}),check_exact=True)


def test_future_replaced_and_removed_exactly_even_inside_a_block():
    r,b=fixture(140)
    rng=np.random.default_rng(43)
    b.close=rng.choice([.5,.75,1,1.25,2],size=len(b))
    b.volume=rng.integers(0,20,len(b))
    cut=r.date.iloc[105]
    keep=b.timestamp<cut
    prefix=m.features(r[r.date<cut],{'A':b[keep]})
    for changed in [False,True]:
        if changed:
            b.loc[~keep,'volume']=0
            b.loc[~keep,'close']=1.
        pd.testing.assert_frame_equal(prefix,m.features(r,{'A':b}).iloc[:105],check_exact=True)


def test_preserves_unsorted_keys_and_other_name_independence():
    r,b=fixture(16)
    mixed=pd.concat([r,r.assign(ticker='B')],ignore_index=True).sample(frac=1,random_state=5).reset_index(drop=True)
    out=m.features(mixed,{'A':b,'B':b.assign(volume=0.)})
    assert out[mixed.ticker=='B'].eq(0).all().all()
    idx=mixed[mixed.ticker=='A'].sort_values('date').index
    pd.testing.assert_frame_equal(out.loc[idx].reset_index(drop=True),m.features(r,{'A':b}),check_exact=True)


@pytest.mark.parametrize('col,value',[('open',0.),('volume',-1.),('close',np.nan),
                                      ('low',1.25),('high',np.inf)])
def test_bad_prices(col,value):
    r,b=fixture()
    b.loc[0,col]=value
    with pytest.raises(ValueError):m.features(r,{'A':b})


def test_grid_checks():
    r,b=fixture()
    with pytest.raises(ValueError):m.features(r,{'A':pd.concat([b,b])})
    with pytest.raises(ValueError):m.features(pd.concat([r,r],ignore_index=True),{'A':b})
    b.loc[0,'timestamp']+=pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):m.features(r,{'A':b})
