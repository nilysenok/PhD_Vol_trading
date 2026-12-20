"""Alternate execution clock and an independent count of shared bars."""
import numpy as np
from check_signals import robust
from series02.verify import old_median
from series05.verify_loss import previous
from .verify_wait import base,protect,confirm
from .verify_evening import validate


def pressure(p,t,h):
    r=np.log(p.close[:,:,h-1]/p.open[:,:,t])
    for z in range(t,h):
        r[~np.isfinite(p.close[:,:,z])]=np.nan
    s=robust(r)
    return (s>0)&(r<np.minimum(0.,old_median(r)-3*s))


def schedule(p):
    a=np.zeros_like(p.close[:,:,0],bool)
    for j in range(17):
        a[p.first+(-3*j)%26::26,j]=True
    return a


def verify_intersection(p,rows,ref,v,cfg):
    live=set()
    by_id={}
    for i,a in enumerate(ref):
        if a['q']:
            d=int(a['day'])*54
            live.update((a['j'],t) for t in range(d+int(a['buy']),d+int(a['sell'])))
            by_id[a['day'],a['j']]=i
    other=np.zeros((2,3),np.int64)
    left,right=[],[]
    n=earn=0
    for i,r in enumerate(rows):
        if not r['q']:
            continue
        d=int(r['day'])*54
        if any((r['j'],t) in live for t in range(d+int(r['buy']),d+int(r['sell']))):
            n+=1
            earn+=int(r['net'])
        else:
            other[int(r['day']>=p.split)]+=[1,r['net'],int(r['net']<0)]
        j=by_id.get((r['day'],r['j']))
        if j is not None:
            left.append(i)
            right.append(j)
    assert len(left)==v['common']['X']
    if 'price' in v:
        confirm(p,rows[left],ref[right],v['price'],cfg)
    else:
        p.term_check(rows[left],ref[right],v['matched'],cfg)
    assert (n,earn/100)==(v['shared'],v['attained'])
    for name,y in zip(('other','rest','losses'),(other[:,0],other[:,1]/100,other[:,2])):
        assert np.array_equal(v[name],y)


def bind(p,sig,requests):
    entry=protect(p,sig,base(p),'XD',lambda k,i,j,h:(h,True),dict())
    handlers=dict.fromkeys(entry,p.submitted)
    proofs=[]
    for slot,masks in requests.items():
        entry.update(validate(p,sig,masks,slot))
        handlers.update(dict.fromkeys(masks,p.submitted))
        proofs.append((masks,p.prove_pairs))
    def submitted(row,key,*args):
        return handlers[key](row,key,*args)
    p.submitted=submitted
    def prove(b,v,cfg):
        for keys,rule in proofs:
            reports={k:dict(v[k],common={t:v[k]['common'][t] for t in keys}) for k in keys}
            rule({k:b[k] for k in keys},reports,cfg)
        seen={k:{(r['day'],r['j']) for r in x if r['q']} for k,x in b.items()}
        for k,r in seen.items():
            assert v[k]['common']=={q:len(r&t) for q,t in seen.items()}
        for k in 'ABC':
            verify_intersection(p,b[k],b['X'],v[k],cfg)
    p.prove_pairs=prove
    return entry


def verify316(p,sig):
    growth=previous(p)
    w=schedule(p)
    tests={}
    for k,r,h,length in zip('ABC','TUV',(46,49,51),(3,3,2)):
        tests[h]={r:w,k:growth&pressure(p,h-length,h)}
    return bind(p,sig,tests)


def verify317(p,sig):
    u=pressure(p,43,46)
    a,b,c=[np.zeros_like(u) for _ in range(3)]
    for i,j in zip(*np.where(u)):
        close=p.close[i,j,1:43]
        if i==0 or not np.isfinite(close).all():
            continue
        yesterday=p.close[i-1,j,45]
        a[i,j]=p.open[i,j,1]<close[-1]
        b[i,j]=any(t<yesterday for t in close[:-1]) and p.close[i,j,45]<yesterday<=close[-1]
        c[i,j]=all(z<yesterday for z in p.high[i,j,1:43])
    return bind(p,sig,{46:dict(A=a,B=b,C=c,U=u)})


def check_origins(p,x,y,v):
    live=set()
    for r in y:
        if r['q']:
            t=int(r['day'])*54
            live.update((r['j'],z) for z in range(t+int(r['buy']),t+int(r['sell'])))
    groups=np.zeros((3,2),np.int64)
    money=groups.copy()
    for r in x:
        if not r['q']:
            continue
        t=int(r['day'])*54
        a,b=t+int(r['buy']),t+int(r['sell'])
        first=next((z for z in range(a,b) if (r['j'],z) in live),None)
        pos=(0 if first is None else 1 if first==a else 2,int(r['day']>=p.split))
        groups[pos]+=1
        money[pos]+=r['net']
    assert np.array_equal(groups,v['groups']) and np.array_equal(money/100,v['amounts'])


def verify318(p,sig):
    early={i:pressure(p,i,i+3) for i in range(7,47,3)}
    u=pressure(p,49,51)
    a,b,c=[np.zeros_like(u) for _ in range(3)]
    for i,j in zip(*np.where(u)):
        events=[t for t,m in early.items() if m[i,j]]
        a[i,j]=not events and np.isfinite(p.close[i,j,7:49]).all()
        if events:
            t=max(events)
            level=p.open[i,j,t]
            if p.close[i,j,50]<level:
                b[i,j]=any(p.close[i,j,h]>=level for h in range(t+3,49))
        c[i,j]=i>0 and np.isfinite(p.close[i-1,j,49:51]).all() and p.open[i-1,j,49]>p.close[i-1,j,50]
    entry=bind(p,sig,{51:dict(A=a,B=b,C=c,U=u)})
    first=p.prove_pairs
    def prove(b,v,cfg):
        first(b,v,cfg)
        for k in 'ABC':
            check_origins(p,b[k],b['X'],v[k])
    p.prove_pairs=prove
    return entry
