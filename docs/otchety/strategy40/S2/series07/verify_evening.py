"""Second construction of the calendars, checks of actual submitted amounts."""
from fractions import Fraction
import numpy as np
from series04.verify import reserve
from check_signals import robust
from series02.verify import old_median
from series05.verify_loss import previous
from series06.verify_day import clock_rows


def validate(p,sig,masks,slot=46,short=''):
    y=p.close[:,:,slot-1]
    z=np.full_like(y,np.nan)
    z[1:]=np.log(y[1:]/y[:-1])
    s=robust(z)
    entry={}
    for k,r in masks.items():
        a=reserve(p,r,1 if k in short else 4)
        accepted=a if k=='D' else a&np.isfinite(y)
        accepted=accepted&getattr(p,'permitted',{}).get(k,True)
        for label,x in (('signal',a),('accept',accepted),('entry',np.where(a,slot,2))):
            assert np.array_equal(sig[k+label],x[p.first:])
        for label,x in (('reference',y),('scale',s),('shock',z)):
            assert np.allclose(sig[k+label],x[p.first:],rtol=0,atol=1.e-12,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all()
        assert (sig[k+'weight']==1).all() and (sig[k+'anchor']==(62 if k in short or k in getattr(p,'overnight','') else 224)).all()
        entry[k]=sig[k+'entry']
    def submitted(row,key,i,j,k,money,lot,cfg):
        assert k==slot+cfg.delay
        guard=Fraction(str(p.close[i,j,slot-1]))*201/200
        qty=lot*(money//(guard*lot*Fraction(10000+cfg.bp,10000)))
        assert row['guard']==float(guard) and row['posted']==qty
        o=p.open[i,j,k]
        reason=('sub_lot' if qty==0 else 'no_open' if not np.isfinite(o)
                else 'guard' if Fraction(str(o))>guard else '')
        if reason:
            assert row['status']==reason
            return None
        assert row['route']=='market'
        return o,qty
    p.submitted=submitted
    def prove(b,v,cfg):
        sets={}
        sums={}
        for key,x in b.items():
            a=x if key=='D' else x[np.isin(x['status'],['filter','no_budget'])]
            assert not a['posted'].any() and not a['guard'].any()
            assert v[key]['refused']==sum(x['status']=='guard') and v[key]['debit']==sum(x['debit'])/100
            assert v[key]['unposted']==sum(x['status']=='filter') and v[key]['no_open']==sum(x['status']=='no_open')
            sets[key]=set()
            totals=sums[key]=np.zeros((2,2))
            for r in x:
                if r['q']:
                    d=r['day']
                    sets[key].add((int(d),int(r['j'])))
                    i=p.first+d
                    a=p.market[i,r['buy'],0]
                    e=p.market[i+r['sell']//54,r['sell']%54,0]
                    if np.isfinite(a+e):
                        totals[int(d>=p.split)]+=[r['net']-r['debit']*(e-a)/a,r['debit']]
        for key,x in sets.items():
            assert v[key]['common']=={k:len(x&y) for k,y in sets.items()}
            if 'ordinary' in v[key]:
                w=[(a/max(1,u)-b/max(1,t))*min(u,t)/100 for (a,u),(b,t) in zip(sums[key],sums['W'])]
                assert np.allclose(v[key]['ordinary'],w,rtol=0,atol=1.e-6)
    p.prove_pairs=prove
    return entry


def verify314(p,sig):
    strong=previous(p)
    e=p.close[:,:,45]
    valid=np.isfinite(e)&strong
    a,b,c,u,v,seen,w=[np.zeros_like(strong) for _ in range(7)]
    for slot,z,s,hits in clock_rows(p):
        valid&=np.isfinite(z)&(s['A']>0)&(s['B']>0)&np.isfinite(p.close[:,:,slot-6:slot]).all(2)
        hit=hits[0]
        a|=hit&~seen&(p.open[:,:,slot]>e)
        seen|=hit
        vol=(p.low[:,:,slot:slot+3]*p.volume[:,:,slot:slot+3]).sum(2)
        vol[~np.isfinite(z)]=np.nan
        active=vol>old_median(vol)
        b|=hit&active&(p.close[:,:,slot+2]>=e)
        pos=(z>0)&(z>old_median(z)+3*s['A'])&strong&(s['A']>0)&(s['B']>0)
        v|=pos&np.isfinite(p.close[:,:,slot-6:slot]).all(2)&active&(p.close[:,:,slot+2]<=e)
    for j in range(17):
        w[p.first+(-3*j)%26::26,j]=True
    p.peer={}
    held=set()
    for i in range(p.first,len(e)-4):
        low=sorted((e[i,j]/e[i-1,j],j) for j in range(17) if a[i,j] and e[i,j]<e[i-1,j])
        if not low:
            continue
        _,j=low[0]
        def growth(t):
            return e[i-1,t]/e[i-50,t]
        other=[(abs(growth(t)-growth(j)),t) for t in range(17) if strong[i,t] and e[i,t]>=e[i-1,t]]
        if not other:
            continue
        _,h=min(other)
        if (i,j) in held or (i,h) in held:
            continue
        c[i,j]=u[i,h]=True
        p.peer['C',i,j]=h
        p.peer['U',i,h]=j
        held.update((m,n) for m in range(i,i+5) for n in (j,h))
    masks=dict(A=a,B=b,C=c,D=a,T=valid&~seen,U=u,V=v,W=w)
    entry=validate(p,sig,masks)
    for k in 'ABDTVW':
        for d,j in zip(*np.where(sig[k+'signal'])):
            p.peer[k,p.first+d,j]=j
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k,r in b.items():
            for x in r:
                d,j=x['day'],x['j']
                assert x['pair_id']==(d+1 if k in 'CU' else 0)
                assert x['mate']==(p.peer[k,p.first+d,j] if k in 'CU' else -1)
        n=[0,0]
        only=[0,0]
        money=[0.,0.]
        for x,y in zip(b['C'],b['U']):
            assert x['limit']==y['limit'] and x['day']==y['day']
            if min(x['q'],y['q'])==0:
                only[0]+=int(x['q']>0)
                only[1]+=int(y['q']>0)
                continue
            def rate(r):
                i=p.first+r['day']
                start=p.market[i,r['buy'],0]
                end=p.market[i+r['sell']//54,r['sell']%54,0]
                return (r['net']-r['debit']*(end-start)/start)/r['debit']
            delta=rate(x)-rate(y)
            if np.isfinite(delta):
                half=int(x['day']>=p.split)
                n[half]+=1
                money[half]+=delta*min(x['debit'],y['debit'])/100
        assert n==v['C']['matches'] and only==[v['C']['only_left'],v['C']['only_right']]
        assert np.allclose(v['C']['matched'],money,atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry


def verify315(p,sig):
    import pandas as pd
    from series03.verify_orders import recovery
    e=pd.DataFrame(p.close[:,:,45])
    r=e.shift()
    x=r/e.shift(21)
    a=(x.rank(axis=1,method='first')<=8).values&x.notna().all(axis=1).values[:,None]
    v=np.log(e.div(p.market[:,45,3],axis=0)).shift()
    d=v-v.rolling(20).mean()
    b=((d>0)&(d.shift(5)<=0)).values
    mv=r.rolling(50).mean()
    mins=r.rolling(2).min()
    c=((r<mv)&(mins.diff(2)>0)&(mins.diff(2).shift(2)>0)).values
    selected=np.zeros_like(a)
    prior=np.zeros_like(a)
    for t,z,sc,hits in clock_rows(p):
        valid=(sc['A']>0)&(sc['B']>0)&np.isfinite(p.close[:,:,t-6:t]).all(2)
        hit=(z<0)&(z<old_median(z)-3*sc['A'])&valid
        selected|=~prior&hit&(e.values<p.open[:,:,t])
        prior|=hit
    old=previous(p)
    ok=np.isfinite(mv.values)&~old&selected
    raw=dict(A=ok&a,B=ok&b,C=ok&c,D=selected,T=selected&old,U=selected,H=recovery(p)[2])
    entry=validate(p,sig,raw,short='H')
    previous_proof=p.prove_pairs
    def prove(b,v,cfg):
        previous_proof(b,v,cfg)
        busy=set()
        for a in b['H']:
            if a['q']:
                d=int(a['day'])*54
                busy.update((a['j'],t) for t in range(d+int(a['buy']),d+int(a['sell'])))
        def totals(k):
            result=np.zeros((2,2))
            for a in b[k]:
                if a['q']:
                    i=p.first+a['day']
                    st=p.market[i,a['buy'],0]
                    end=p.market[i+4,a['sell']%54,0]
                    if np.isfinite(st+end):
                        result[int(a['day']>=p.split)]+=[a['net']-a['debit']*(end-st)/st,a['debit']]
            return result
        for k in 'ABC':
            n=earned=0
            rest=np.zeros((2,3),np.int64)
            for x in b[k]:
                if x['q']:
                    d=int(x['day'])*54
                    if any((x['j'],t) in busy for t in range(d+int(x['buy']),d+int(x['sell']))):
                        n+=1
                        earned+=x['net']
                    else:
                        rest[int(x['day']>=p.split)]+=[1,x['net'],int(x['net']<0)]
            assert (n,earned/100)==(v[k]['shared'],v[k]['attained'])
            assert np.array_equal(rest[:,0],v[k]['other']) and np.array_equal(rest[:,2],v[k]['losses'])
            assert np.array_equal(rest[:,1]/100,v[k]['rest'])
            amounts=[min(l,r)*(x/max(1,l)-y/max(1,r))/100 for (x,l),(y,r) in zip(totals(k),totals('T'))]
            assert np.allclose(v[k]['leaders'],amounts,rtol=0,atol=1.e-6)
    p.prove_pairs=prove
    return entry
