"""Reconstruct fourth-morning occupancy from fulfilled intervals, independent of wallet state."""
from rules81 import SECTORS
from k12dev import NAMES
import numpy as np
from series04.verify import reserve
from series03.verify_orders import up
from series07.verify_final import flow_check
from .verify_conditional import schedule
from .verify_horizon import earliest_net


def snapshot(p,sig,choose):
    entries=schedule(p,sig)
    n=reserve(p,up(p)[2],5)
    def inspect(books,cfg):
        p.decisions={}
        for k,r in books.items():
            first=r['day'].astype(np.int64)*54+r['buy']
            end=r['day'].astype(np.int64)*54+r['sell']
            empty=r['q']==0
            assert np.all(r['release']==r['day']+(4 if k=='X' else 8))
            assert np.all(r['review_at'][empty]==-1)
            assert all(not r[h][empty].any() for h in ('owners','ready','kept'))
            assert np.all(r['nday'][empty]==-1)
            for d0 in np.unique(r['day'][~empty]):
                d=int(d0)
                now=(d+4)*54+8
                i=p.first+d
                active=set(map(int,r['j'][(first<now)&(end>=now)&~empty]))
                paid=r[(r['day']==d)&~empty]
                eligible={}
                for a in paid:
                    j=int(a['j'])
                    t=-1 if k=='X' else next((d+h for h in range(4) if n[i+h,j]),-1)
                    assert j in active and a['nday']==t and a['buy']<45
                    if t<0 and k!='X':
                        eligible[j]=a
                selected=choose(p,sig,k,d,eligible,active,cfg)
                for a in paid:
                    j=int(a['j'])
                    assert a['review_at']==now
                    for label,group in zip(('owners','ready','kept'),(active,set(eligible),selected)):
                        assert set(h for h in range(17) if int(a[label])>>h&1)==group
                    p.decisions[k,i,j]=440 if j in selected else 224
    p.snapshot=inspect
    p.expected=lambda k,i,j,*args:p.decisions[k,i,j]
    def prove(b,v,cfg):
        for k,r in b.items():
            net=[0.,0.]
            for x in r[r['q']>0]:
                d=int(x['day'])
                net[int(d>=p.split)]+=int(x['net'])/100
                for h in range(1,1+int(x['sell'])//54):
                    net[int(d>=p.split)]-=int(x['debit'])*p.rf[d+h]/100
            assert np.allclose(net,v[k]['adjusted'],atol=1.e-6,rtol=0)
            if k not in 'ABC':
                continue
            early=earliest_net(r,p.split)-earliest_net(b['X'],p.split)
            assert [early/100,(sum(r['net'])-sum(b['X']['net'])-early)/100]==v[k]['frequent']
            for ctrl,name in zip('UT',('changes','extended')):
                ref=b[ctrl]
                flow_check(p,r,ref,v[k] if ctrl=='U' else v[k]['short'],cfg)
                diff=[0,0]
                for a,z in zip(r,ref):
                    assert a['day']==z['day'] and a['j']==z['j']
                    if min(a['q'],z['q'])>0 and a['due']!=z['due']:
                        diff[int(a['day']>=p.split)]+=1
                assert v[k][name]==diff
    p.prove_pairs=prove
    return entries


def verify360(p,sig):
    def choose(p,sig,k,d,pool,active,cfg):
        names=set(pool)
        if k in 'XT':
            return set()
        if k=='A':
            groups=[{NAMES.index(n) for n in s.split()} for s in SECTORS]
            for group in groups:
                if len(group-active)<len(group&active):
                    names-=group
        if k in 'AU':
            return names
        ranks=[]
        for j in names:
            score=pool[j]['buy']
            if k=='B':
                f=p.close[p.first+d+4,j,1]
                if not np.isfinite(f):
                    continue
                score=f/sig[k+'reference'][d,j]
            ranks.append((score,j))
        return {min(ranks)[1]} if ranks else set()
    return snapshot(p,sig,choose)


def verify361(p,sig):
    def rank(k,i,j,q):
        if k=='A':
            return p.close[i,j,1]/sig[k+'reference'][i-p.first-4,j]
        h=i-4 if k=='B' else i
        def value(t):
            if not p.present[t,j,53]:
                return np.nan
            if k=='C':
                return p.volume[t,j,8]
            valid=p.present[t,j]
            return np.sum(p.volume[t,j,valid]*p.low[t,j,valid])
        history=[value(t) for t in range(h-40,h)]
        last=[x for x in history if np.isfinite(x)][-20:]
        if len(last)<20:
            return np.nan
        numerator=q if k=='C' else sum(value(t) for t in range(i-3,i))/3
        return numerator/np.median(last)
    def choose(p,sig,k,d,pool,active,cfg):
        i=p.first+d+4
        ordered=sorted((int(a['buy']),j) for j,a in pool.items() if
                       sig[k+'reference'][d,j]>p.close[i,j,1])
        ids=[j for h,j in ordered[:2]] if len(ordered)>1 else []
        for j in ids:
            assert pool[j]['pair_id']==d+1 and pool[j]['mate']==sum(ids)-j
        if k=='T' or not ids:
            return set()
        if k=='U':
            return set(ids)
        scores=[(rank(k,i,j,int(pool[j]['q'])),j) for j in ids]
        return {min(scores)[1]} if all(np.isfinite(h) for h,j in scores) else set()
    entries=snapshot(p,sig,choose)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k,r in b.items():
            first=r['pair_id']>0
            assert np.all(r['mate'][~first]==-1) and np.all(r['q'][first]>0)
            for d in np.unique(r['day'][first]):
                a=r[r['day']==d]
                pool={int(x['j']):x for x in a if x['q'] and x['nday']==-1 and k!='X'}
                choose(p,sig,k,int(d),pool,set(),cfg)
                assert np.sum(a['pair_id']>0)==2
            if k not in 'ABC':
                continue
            for key in 'TU':
                y=b[key]
                values=np.zeros((2,4))
                for d in np.unique(r['day'][first]):
                    ids=np.flatnonzero((r['day']==d)&first)
                    if any(y['mate'][h]!=r['mate'][h] for h in ids):
                        continue
                    if all(y['due'][h]==r['due'][h] for h in ids):
                        continue
                    weight=min(int(row[h]['debit']) for h in ids for row in (r,y))
                    cash=0.
                    indexed=0.
                    valid=True
                    for h in ids:
                        a,z=r[h],y[h]
                        net=int(a['net'])/int(a['debit'])-int(z['net'])/int(z['debit'])
                        cash+=weight*net
                        def move(x):
                            t,u=divmod(int(x['sell']),54)
                            return p.market[d+p.first+t,u,0]/p.market[d+p.first,x['buy'],0]
                        diff=move(z)-move(a)
                        if np.isfinite(diff):
                            indexed+=min(a['debit'],z['debit'])*(net+diff)
                        else:
                            valid=False
                    values[int(d>=p.split)]+=[1,cash/100,indexed/100,valid]
                assert np.allclose(v[k]['pair_'+key.lower()],values,rtol=0,atol=1.e-6)
    p.prove_pairs=prove
    return entries


def verify368(p,sig):
    from fractions import Fraction
    from statistics import median
    def past(i,j,h,cfg,count=False):
        x=p.high if cfg.upper else p.low
        values=[]
        for t in range(i-1,i-41,-1):
            if np.isfinite(p.close[t,j,-1]+p.volume[t,j,h]):
                values.append(p.volume[t,j,h]*(1 if count else x[t,j,h]))
                if len(values)==20:
                    return Fraction(str(median(values)))
        return 0
    def choice(p,sig,k,d,pool,active,cfg):
        if k in 'TX':
            return set()
        if k=='B':
            return {j for j,a in pool.items() if
                    past(p.first+d+4,j,8,cfg,True)*cfg.participation>=100*int(a['q'])}
        return set(pool)
    entries=snapshot(p,sig,choice)
    snap=p.snapshot
    def inspect(b,cfg):
        snap(b,cfg)
        p.weights={}
        for k,r in b.items():
            first=r['day'].astype(np.int64)*54+r['buy']
            end=r['day'].astype(np.int64)*54+r['sell']
            for a in r:
                d,j=int(a['day']),int(a['j'])
                boundary=d*54+int(entries[k][d,j])
                active=set(map(int,r['j'][(first<boundary)&(end>=boundary)&(r['q']>0)]))
                assert a['occupied']==sum(2**j for j in active)
                assert a['cohort']==np.sum((r['day']==d)&(r['buy']==a['buy']))
                group=next((set(g.split()) for g in SECTORS if NAMES[j] in g.split()),set())
                half=k=='C' and any(NAMES[v] in group for v in active)
                p.weights[k,d,j]=.5 if half else 1.
    p.snapshot=inspect
    p.check_weight=lambda k,d,j,prior:p.weights[k,d,j]
    def ceiling(k,i,j,cfg,v):
        if k!='A':
            return v
        d=i-p.first
        slot=int(entries[k][d,j])
        peers=np.flatnonzero(sig['Asignal'][d]&(entries[k][d]==slot))
        return min(past(i,u,slot+cfg.delay,cfg) for u in peers)
    p.verify_ceiling=ceiling
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k in 'ABC':
            x=b[k]
            assert v[k]['amount_changes']==[int(a.sum()) for a in np.split(x['q']!=b['U']['q'],
                                          [np.searchsorted(x['day'],p.split)])]
            assert v[k]['simultaneous']==sum(x['cohort']>1)
            assert v[k]['partial']==sum(x['effective']==.5)
    p.prove_pairs=prove
    return entries
