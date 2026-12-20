

"""Independent evening decisions using the full ledger of executable slots."""
from fractions import Fraction
import numpy as np
from .verify_wait import base,protect,confirm


def verify304(p,sig):
    src=base(p)
    missing=set()
    def when(k,i,j,h):
        if k in 'DT':
            return h,True
        if k=='U':
            return 46,True
        prices=[]
        below=total=0
        start=Fraction(str(p.close[i,j,h-1]))
        for r in range(h,46):
            vol=p.volume[i,j,r]
            px=p.close[i,j,r]
            if not (vol>0 and np.isfinite(px)):
                missing.add((i,j))
                return 46,False
            prices.append(Fraction(str(px)))
            total+=int(vol)
            if prices[-1]<start:
                below+=int(vol)
        if k=='A':
            return 46,sum(prices)/len(prices)<start
        if k=='B':
            return 46,below>total-below
        a=prices[-1]
        return 46,a<start and min(prices)==a and 2*prices.count(a)<len(prices)
    entry=protect(p,sig,src,'ABCDTU',when,dict(A='U',B='U',C='U',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            assert len(missing)==v[k]['incomplete']
            confirm(p,b[k],b['T'],v[k]['original'],cfg)
            n,cash=[0,0],[0,0]
            for r,t in zip(b[k],b['U']):
                if r['q']:
                    assert np.array_equal(r,t)
                    flag=int(46-entry['T'][r['day'],r['j']]>6)
                    n[flag]+=1
                    cash[flag]+=int(r['net'])
            assert n==v[k]['length'] and [x/100 for x in cash]==v[k]['length_net']
    p.prove_pairs=prove
    return entry


def verify305(p,sig):
    from series06.verify_later import neighbors
    from series06.verify_day import observations
    peers=neighbors()
    shocks={h:v for h,y,s,v in observations(p)}
    def when(k,i,j,h):
        a=h-3
        first,last=p.market[i,a,0],p.market[i,h-1,3]
        if k in 'DT':
            return h,True
        if k=='U':
            return 46,True
        if k=='A':
            yes=last>=first
        if k=='B':
            yes=False
            if (j in peers and np.isfinite(first+last)
                    and all(np.isfinite(p.close[i,l,a:h]).all() for l in peers[j])):
                ratio=Fraction(1)
                for l in peers[j]:
                    ratio*=Fraction(str(p.close[i,l,h-1]))/Fraction(str(p.open[i,l,a]))
                own=Fraction(str(p.close[i,j,h-1]))/Fraction(str(p.open[i,j,a]))
                yes=ratio>=1 and own<Fraction(str(last))/Fraction(str(first))
        if k=='C':
            yes=any(shocks[a][i,q] for q in range(17) if q!=j)
        return (46 if yes else h),True
    entry=protect(p,sig,base(p),'ABCDTU',when,dict(A='T',B='T',C='T',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            confirm(p,b[k],b['U'],v[k]['evening'],cfg)
        n=0
        count=[0,0]
        cash=[0.,0.]
        for row in b['B']:
            day,j=row['day'],row['j']
            if not row['q'] or entry['B'][day,j]!=46:
                continue
            n+=1
            i=p.first+day
            gain=[p.open[i+4,a,row['sell']%54]/p.open[i,a,row['buy']]-1 for a in peers[j]]
            if np.isfinite(gain).all():
                m=int(day>=p.split)
                count[m]+=1
                cash[m]+=(row['net']-row['debit']*sum(gain)/len(gain))/100
        assert n==v['B']['delayed'] and count==v['B']['tracked']
        assert np.allclose(cash,v['B']['sector'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry


def verify306(p,sig):
    from series03.verify_orders import up
    from series04.verify import reserve
    n=up(p)[2]
    prior=reserve(p,n,5)
    def when(k,i,j,h):
        if k in 'DT':
            return h,True
        if k=='U':
            return 46,True
        if not n[i,j]:
            return 46,k!='C'
        if k=='B':
            return 51,p.close[i,j,50]>=p.close[i,j,45]
        return 46,k=='C'
    entry=protect(p,sig,base(p),'ABCDTU',when,dict(A='U',B='U',C='U',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            i,j=p.first+r['day'],r['j']
            raw=n[i,j]
            late=prior[i,j]
            for label,mask in zip(('raw','prior'),(raw,late)):
                assert sum(r['q'][mask]>0)==v[k][label] and sum(r['net'][mask])/100==v[k][label+'_net']
            if k in 'ABC':
                confirm(p,r,b['T'],v[k]['original'],cfg)
                confirm(p,r[raw],b['T'][raw],v[k]['on_n'],cfg)
        for a,c,u in zip(b['A'],b['C'],b['U']):
            assert np.array_equal(c if n[p.first+u['day'],u['j']] else a,u)
    p.prove_pairs=prove
    return entry
