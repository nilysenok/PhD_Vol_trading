

"""Independent event-time construction and signed attribution for joint schedules."""
import numpy as np
from series03.verify_orders import recovery
from series04.verify import reserve
from .verify_final import flow_check,protected_fill
from .verify_late import pressure
from check_signals import robust


def late(p,slot=51):
    y=p.close[:,:,slot-1]
    z=np.log(y/np.roll(y,1,axis=0))
    z[0]=np.nan
    return y,z,robust(z)


def check(p,sig,sources,codes,due,last):
    entries={}
    for k,index in codes.items():
        yes=index>0
        slot=np.full(index.shape,2)
        vals=np.full((3,*index.shape),np.nan)
        for n,(clock,inputs) in sources.items():
            where=index==n
            slot[where]=np.broadcast_to(clock,index.shape)[where]
            for z,t in zip(vals,inputs):
                z[where]=t[where]
        for name,val in zip(('reference','shock','scale'),vals):
            assert np.allclose(sig[k+name],val[p.first:],atol=1.e-12,rtol=0,equal_nan=True)
        allowed=np.zeros_like(yes)
        for i,j in zip(*np.where(yes)):
            assert 0<slot[i,j]<=51
            allowed[i,j]=np.isfinite(p.close[i,j,slot[i,j]-1])
        for name,val in [('entry',slot),('signal',yes),('accept',allowed),('origin',index),
                         ('anchor',due[k]),('release',np.where(yes,last[k],-1))]:
            assert np.array_equal(sig[k+name],val[p.first:])
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        entries[k]=slot[p.first:]
    p.submitted=lambda *args:protected_fill(*args,p)
    return entries


def verify335(p,sig):
    z,s,u,_=recovery(p)
    h=reserve(p,u,1)
    e=reserve(p,pressure(p,49,51),4)
    values=late(p)
    src={1:(46,(p.close[:,:,45],z,s)),2:(51,values),3:(51,values)}
    codes={k:np.zeros(h.shape,int) for k in 'ABCTU'}
    due={k:np.full(h.shape,224) for k in codes}
    last={k:np.full(h.shape,-1) for k in codes}
    codes['T'][h]=1
    due['T'][h]=62
    for i,j in zip(*np.where(h)):
        last['T'][i,j]=i-p.first+1
    for i,j in zip(*np.where(e)):
        for k in 'CU':
            codes[k][i,j]=2
            last[k][i,j]=i-p.first+4
        if h[i,j]:
            due['C'][i,j]=62
    for k in 'AB':
        for i in range(p.first,len(h)):
            for j in np.flatnonzero(e[i]|h[i]):
                d=i-p.first
                if max(last[k][i-4:i,j])>=d:
                    continue
                chosen=bool(h[i,j])
                codes[k][i,j]=1 if chosen else 2
                due[k][i,j]=62 if chosen else 224
                postpone=k=='B' and chosen and e[i,j]
                last[k][i,j]=d+(1 if chosen and not postpone else 4)
                if postpone:
                    codes[k][i+2,j],last[k][i+2,j],due[k][i+2,j]=3,d+4,116
    entries=check(p,sig,src,codes,due,last)
    def snapshot(b,cfg):
        p.sold={(x['day'],x['j']) for x in b['B'] if x['origin']==1 and x['q'] and 54<=x['sell']<108}
    def weight(k,d,j,prior):
        return int(codes[k][p.first+d,j]!=3 or (d-2,j) in p.sold)
    p.snapshot,p.check_weight=snapshot,weight
    def prove(b,v,cfg):
        for k,x in b.items():
            groups=np.zeros((3,2),np.int64)
            actions=[0,0]
            prev={}
            for r in x:
                d,j=int(r['day']),r['j']
                i=p.first+d
                a=codes[k][i,j]
                assert (r['origin'],r['release'],r['episode'])==(a,last[k][i,j],d-2 if a==3 else d)
                if a==3:
                    assert prev[j]==d+2 and r['release']==d+2
                else:
                    assert prev.get(j,-1)<d
                    prev[j]=r['release']
                assert not r['q'] or d+int(r['sell'])//54<=r['release']
                if r['q']:
                    groups[a-1]+=[1,r['net']]
                    take=k=='A' and a==1 or k=='B' and a==3 or k=='C' and r['sell']<108
                    actions[int(d>=p.split)]+=int(take)
            t=v[k]
            assert np.array_equal(t['counts'],groups[:,0]) and np.array_equal(t['pieces'],groups[:,1]/100)
            if k in 'ABC':
                assert actions==t['actions']
                for r in ('TUA' if k=='B' else 'TU'):
                    flow_check(p,x,b[r],t[r],cfg)
    p.prove_pairs=prove
    return entries
