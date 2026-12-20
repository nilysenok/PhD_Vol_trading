"""Independently assign M/L reservations, clocks and prior states."""
import numpy as np
from series05.verify_loss import hits
from series06.verify_pause import original_group
from series07.verify_wait import base
from series03.verify_orders import up
from series04.verify import reserve
from series07.verify_final import protected_fill,flow_check
from .verify_horizon import earliest_net


def shared(p,x,y):
    mask=np.full((17,len(p.days)*54),-1,int)
    for a in y[y['q']>0]:
        t=54*int(a['day'])
        mask[a['j'],t+int(a['buy']):t+int(a['sell'])]=t+int(a['buy'])
    amounts=np.zeros((2,3,3),np.int64)
    for a in x[x['q']>0]:
        d,j=int(a['day']),a['j']
        start=d*54+int(a['buy'])
        end=d*54+int(a['sell'])
        v=mask[j,start:end]
        valid=p.present[p.first+d:p.first+end//54+1,j].ravel()[int(a['buy']):int(a['sell'])]
        col=1 if (v[0]>=0 and v[0]<start) else 2 if np.any(v>=0) else 0
        amounts[int(d>=p.split),col]+=[1,a['net'],np.sum((v>=0)&valid)]
    return amounts/[1,100,1]


def verify375(p,sig):
    raw,h,vals=base(p)
    dates=reserve(p,raw,8)
    z,sd,m=hits(p)
    strong=original_group(p,m)
    n=reserve(p,up(p)[2],5)
    l=np.zeros_like(m)
    flag=np.zeros_like(m)
    seen=np.full(m.shape,-1,int)
    for i,j in zip(*np.where(dates)):
        for t in range(i+1,i+5):
            flag[t,j]=p.close[t-1,j,45]<vals[0][i,j]
        l[i+4,j]=p.close[i+4,j,1]<vals[0][i,j]
        candidates=np.flatnonzero(n[i:i+4,j])
        if candidates.size:
            seen[i+4,j]=i-p.first+int(candidates[0])
    slots={}
    for k in 'ABCTUVW':
        active=reserve(p,m if k=='U' else l if k=='W' else m|l,4)
        ix=np.zeros_like(m,int)
        end=np.full_like(ix,-1)
        deadline=np.full_like(ix,224)
        trigger=np.full_like(ix,-1)
        for i,j in zip(*np.where(active)):
            d=i-p.first
            is_m=m[i,j] and k!='W' and (k not in 'AT' or not l[i,j])
            ix[i,j]=1 if is_m else 2
            end[i,j]=d+4
            trigger[i,j]=d-(1 if is_m else 4)
            if k in 'TV' or (is_m and (not strong[i,j] or k=='C' and flag[i,j])):
                deadline[i,j]=62
        eligible=active&np.isfinite(np.where(ix==1,p.close[:,:,1],p.close[:,:,7]))
        for field,val in dict(signal=active,accept=eligible,anchor=deadline,origin=ix,release=end,
                              trigger_day=trigger,entry=np.where(ix==2,8,2)).items():
            assert np.array_equal(sig[k+field],val[p.first:])
        slots[k]=sig[k+'entry']
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        for key,a,b in zip(('reference','shock','scale'),(p.close[:,:,45],z,sd),vals):
            v=np.where(ix==1,np.roll(a,1,0),np.where(ix==2,np.roll(b,4,0),np.nan))
            assert np.allclose(v[p.first:],sig[k+key],equal_nan=True,atol=1.e-12,rtol=0)
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        assert np.array_equal(v['W']['hours'],shared(p,b['W'],b['U']))
        for k,r in b.items():
            effects=np.zeros((2,5,2),np.int64)
            for x in r:
                d,j=int(x['day']),int(x['j'])
                i=d+p.first
                for field in ('origin','trigger_day','release'):
                    assert x[field]==sig[k+field][d,j]
                assert x['nday']==(d-1 if x['origin']==1 else seen[i,j])
                assert x['sell']<0 or d+int(x['sell'])//54<=x['release']
                assert x['q'] or x['status']!='filter' or x['posted']==0
                if x['q']:
                    late=x['origin']==2
                    for a,cond in enumerate([late,m[i,j] and l[i,j],strong[i,j] and flag[i,j],
                                             x['sell']//54==4,late and x['nday']>=0]):
                        if cond:
                            effects[int(d>=p.split),a]+=[1,x['net']]
            if k not in 'ABC':
                continue
            assert np.array_equal(effects/[1,100],v[k]['effects'])
            flow_check(p,r,b['T' if k=='A' else 'V'],v[k],cfg)
            for key in 'UW'+dict(A='',B='A',C='B')[k]:
                t=v[k][key]
                flow_check(p,r,b[key],t,cfg)
                first=earliest_net(r,p.split)-earliest_net(b[key],p.split)
                assert [first/100,(sum(r['net'])-sum(b[key]['net'])-first)/100]==t['money']
    p.prove_pairs=prove
    return slots


def verify376(p,sig):
    from .verify_join import verify376
    return verify376(p,sig)


def verify377(p,sig):
    from .verify_join import verify377
    return verify377(p,sig)
