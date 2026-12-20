"""Audit unchanged order and membership independently, never choose an economic tie tolerance."""
from fractions import Fraction
import numpy as np
import pandas as pd

from r05_adapter import PAPERS,TRADE,END,require
EPS = 2.e-12
RANK,SELECT = 'best5_ranking','best5_selected'
PRIMARY = 'ticker vhod vyhod storona ves cena_vhoda cena_vyhoda barov rezultat prichina trade_id'.split()


def equal(x,y):
    return x.eq(y).fillna(False)|(x.isna()&y.isna())


def exact(x,y,fields):
    require(len(x)==len(y) and x.index.equals(y.index),'keys')
    for k in fields:
        require(equal(x[k],y[k]).all(),'field '+k)


def only(frame):
    require(not frame.duplicated(['ticker','vhod']).any() and not frame.trade_id.duplicated().any(),
            'duplicate key')
    return frame.reset_index(drop=True)


def nbest(n,p):
    return min(n,max(1,round(n*(p/100.))))


def single(tables):
    t,r,s = [only(tables[k]) for k in ('trades',RANK,SELECT)]
    n = len(t)
    count = nbest(n,5)
    require(set(t)==set(PRIMARY) and set(r)==set(PRIMARY+['rank','removed']) and
            set(s)==set(r)|{'deduction_day'} and len(s)==count and len(r)==n,'inventory')
    require(np.array_equal(t.trade_id.to_numpy(),np.arange(n)) and
            np.array_equal(r['rank'].to_numpy(),np.arange(n)+1) and
            np.array_equal(r.removed.to_numpy(),np.arange(n)<count),'discrete fields')
    if n:
        require(t.ticker.isin(PAPERS).all() and (t.vhod>=TRADE).all() and
                (t.vhod.dt.normalize()<=END).all() and (t.vyhod.isna()|(t.vyhod>t.vhod)).all()
                and (t.cena_vyhoda.isna()==t.vyhod.isna()).all() and (t.barov>0).all() and
                np.isfinite(t.rezultat).all(),'trade data')
    expected = t.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],
                             kind='stable').reset_index(drop=True)
    exact(expected,r,PRIMARY)
    keys = [(-float(q.rezultat),q.vhod,q.ticker) for q in r.itertuples()]
    require(all(i<j for i,j in zip(keys,keys[1:])),'non-strict rank')
    exact(r.head(count),s,list(r))
    if count:
        last = tables['dni'].groupby('ticker').den.max()
        stamp = s.vyhod.dt.normalize().fillna(s.ticker.map(last))
        require(stamp.notna().all() and equal(s.deduction_day,stamp).all(),'deduction time')
    return t,r,s


def blocks(ix):
    """Return half-open maximal inseparable runs, excluding singletons."""
    n = len(ix)
    require(np.array_equal(np.sort(ix),np.arange(n)),'permutation')
    cuts = np.flatnonzero(np.maximum.accumulate(ix)==np.arange(n))+1
    answer = [(int(a),int(b)) for a,b in zip(np.r_[0,cuts],cuts) if b-a>1]
    merged = []
    for lo,hi in sorted((min(i,int(j)),max(i,int(j))+1) for i,j in enumerate(ix) if i!=j):
        if merged and merged[-1][1]>lo:
            merged[-1] = merged[-1][0],max(hi,merged[-1][1])
        else:
            merged.append((lo,hi))
    require(merged==answer,'independent permutation check')
    return answer


def edge(x,n):
    if not 0<n<len(x):
        return None
    gap = float(x[n-1])-float(x[n])
    require(gap>=0.,'inverted')
    return dict(equal=gap==0.,close=gap<=EPS,uncertain=gap<=2*EPS)


def ratio(q):
    if pd.isna(q.vyhod):
        return None
    return Fraction(float(q.cena_vyhoda))/Fraction(float(q.cena_vhoda))


def audit(left,right,size=False):
    a,b = single(left),single(right)
    ta,ra,sa = a
    tb,rb,sb = b
    excluded = {'rezultat'} if not size else {'rezultat','ves','prichina'}
    exact(ta,tb,[k for k in PRIMARY if k not in excluded])
    factor = 2000/2001 if size else 1.
    if size:
        require((ta.ves*factor==tb.ves).all(),'size')
    v,w = ta.rezultat.to_numpy(float)*factor,tb.rezultat.to_numpy(float)
    require(np.isfinite(v).all() and np.isfinite(w).all(),'invalid money')
    peak = float(np.max(np.abs(v-w),initial=0.))
    require(peak<=EPS,'cash mismatch by trade')
    n = len(ta)
    x,y = ra.trade_id.to_numpy(int),rb.trade_id.to_numpy(int)
    ix = np.argsort(y)[x]
    parts = blocks(ix)
    outcomes = [ratio(q) for q in ta.itertuples()]
    moved = int((x!=y).sum())
    edges = {}
    firm = True
    for p in (1,5,10):
        count = nbest(n,p)
        crossover = len(set(x[:count])-set(y[:count]))
        require(bool(crossover)==any(l<count<h for l,h in parts),'crossing proof')
        marks = [edge(ta.rezultat.to_numpy(float)[x],count),edge(w[y],count)]
        if crossover or any(k and k['uncertain'] for k in marks):
            firm = False
        edges[str(p)] = dict(cross=crossover,author=marks[0],independent=marks[1])
    common = set(sa.trade_id)&set(sb.trade_id)
    exact(sa.set_index('trade_id').loc[sorted(common)],sb.set_index('trade_id').loc[sorted(common)],
          ['ticker','vhod','vyhod','barov','deduction_day'])
    total_both = int((sa.trade_id!=sb.trade_id).sum())
    ratios,over = 0,0
    worst = 0.
    wide = 0
    for lo,hi in parts:
        ids = x[lo:hi]
        require(set(ids)==set(y[lo:hi]),'interval identity')
        spread = max(float(np.ptp(v[ids])),float(np.ptp(w[ids])))
        worst = max(worst,spread)
        wide = max(wide,hi-lo)
        over += int(spread>EPS)
        rr = {outcomes[k] for k in ids}
        ratios += int(len(rr)==1 and None not in rr)
    return dict(rows=n,selected=len(sa),checked_key_duration=True,checked_exact_orders=True,
         changed_ids=moved,changed_bars=int((ra.barov!=rb.barov).sum()),maximum_error=peak,
         sign_changes=int((np.sign(v)!=np.sign(w)).sum()),selected_order_delta=total_both,
         moved_blocks=len(parts),largest_block=wide,same_price_ratio=ratios,
         span_above_tolerance=over,maximum_span=worst,
         max_shift=int(np.max(np.abs(ix-np.arange(n)),initial=0)),edges=edges,
         boundaries_separated=firm)


def verdict(e):
    if e['edges']['5']['cross']:
        return 'STOP_REMOVAL'
    if e['span_above_tolerance'] or e['sign_changes']:
        return 'STOP_NUMERIC'
    if not e['boundaries_separated']:
        return 'STOP_BOUNDARY'
    return 'PERMUTATION' if e['changed_ids'] else 'IDENTICAL_ORDER'
