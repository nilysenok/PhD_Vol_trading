"""Reconcile the 17 exact leave-one-out identities and the separate year bound."""
from fractions import Fraction as Q
from .ledger import integer,numeric,bit,excluded
from .annual import sensitivity
from .groups import close,year_bound

KINDS=('original','fresh','exact')
SIDES=('left','right')
USAGE='dates buys papers'.split()


def coverage(r):
    w=integer(r['weight'])
    common=integer(r['cells'])
    assert 0<=common<=w and bool(common)==bool(w)
    enough=True
    for side in SIDES:
        whole,kept=([integer(r[prefix+side+'_'+key]) for key in USAGE] for prefix in ('raw_',''))
        assert all(m>=n>=0 for m,n in zip(whole,kept))
        assert w<=kept[1] and bool(kept[1])==bool(w)
        for dates,buys,papers in (whole,kept):
            assert max(dates,papers)<=buys<=dates*papers and papers<=17
        enough=enough and kept[0]>=20 and kept[2]>=5
    return w,enough


def components(r):
    w,enough=coverage(r)
    totals=[w]
    signs=[]
    for k in KINDS:
        a,b=r[k+'_left'],r[k+'_right']
        val=sensitivity(a,b,w,r[k],r[k+'_sign'])
        for suffix,amount in [('_m1',Q(a)),('_m2',Q(b))]:
            if w:
                close(r[k+suffix],amount*10000/w,r['axis'])
            else:
                assert r[k+suffix]==''
        if w:
            positive=integer(r[k+'_positive_mass'])
            assert 0<=positive<=w and (val<=0 or positive>0) and (positive<w or val>0)
            assert numeric(r[k+'_upper'])>=numeric(r[k]) and numeric(r[k+'_upper'])>=0
            signs.append((val>0)-(val<0))
        else:
            assert r[k+'_upper']=='' and integer(r[k+'_positive_mass'])==0
        totals.extend([Q(a),Q(b)])
    if not w:
        assert r['stable']==''
    else:
        assert bit(r['stable'])==(len(set(signs))==1)
    return tuple(totals),enough,tuple(signs)


def axes(part,weights,tickers,rows):
    assert set(rows)=={'net','move'}
    records={}
    basic={}
    metadata=['weight','cells',*[pre+s+'_'+field for pre in ('','raw_') for s in SIDES for field in USAGE]]
    for outcome in ('move','net'):
        by=rows[outcome]
        subtotal={}
        for name,r in by.items():
            assert r['part']==part and r['axis']==outcome and r['omission']==name
            stats=[integer(r[k]) for k in metadata]
            assert basic.setdefault(name,stats)==stats
            subtotal[name]=components(r)
        base=subtotal['all'][0]
        excluded(tickers,weights,base,{k:subtotal[k][0] for k in tickers})
        years={k:q[0][0] for k,q in subtotal.items() if k!='all' and k not in tickers}
        records[outcome]=(subtotal,year_bound(part,base[0],years))
    return records
