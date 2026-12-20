"""Reconstruct fixed-window entries and delayed purchases from the source calendar."""
import numpy as np
from check_signals import robust
from series04.verify import reserve
from series07.verify_late import pressure
from series07.verify_final import protected_fill
from series07.verify_sales import compare
from series07.verify_prior import cash330
from .verify_horizon import earliest_net


def calendar(p):
    reg=np.zeros_like(p.present[:,:,0])
    for j in range(reg.shape[1]):
        reg[p.first+(-j*7)%36::36,j]=True
    return reg


def exposure(p,x,y=None):
    total=np.zeros((2,3))
    for n,r in enumerate(x):
        if not r['q']:
            continue
        d=int(r['day'])
        i=d+p.first
        entry=p.market[i,r['buy'],0]
        def sale(a):
            h,t=divmod(int(a['sell']),54)
            return p.market[i+h,t,0]
        z=r['net']-r['debit']*(sale(r)-entry)/entry
        if y is not None:
            a=y[n]
            assert a['debit']==r['debit']
            z-=a['net']-a['debit']*(sale(a)-entry)/entry
        if np.isfinite(z):
            total[int(d>=p.split)]+=[z/100,r['debit']/100,1]
    return total


def equivalent(x,y,v):
    result=[]
    for (a,u,_),(b,w,_) in zip(x,y):
        result.append((a/max(1,u)-b/max(1,w))*min(u,w))
    assert np.allclose(result,v,rtol=0,atol=1.e-6)


def outside(p,x,y,r):
    z=np.zeros((2,2),np.int64)
    keys=set(zip(x['day'],x['j']))
    for v in y:
        if v['q'] and (v['day'],v['j']) not in keys:
            z[int(v['day']>=p.split)]+=[1,v['net']]
    assert np.array_equal(z/[1,100],r)


def verify347(p,sig):
    reg=calendar(p)
    before=np.isfinite(p.close[:,:,1:43]).all(2)
    entries={}
    for h,arms,direction in [(25,'ATXHWM',True),(46,'BURIYJ',before&(p.close[:,:,42]>p.open[:,:,1])),
                             (46,'CVZK',before&(p.close[:,:,42]<p.open[:,:,1]))]:
        a=p.open[:,:,h-3]
        c=p.close[:,:,h-1]
        z=np.log(c/a)
        z[~np.isfinite(p.close[:,:,h-3:h]).all(2)]=np.nan
        shock=pressure(p,h-3,h)&direction
        flat=(z>=0)&direction&reg
        for n,k in enumerate(arms):
            plan=reserve(p,shock if n<3 else flat if n==3 else reg,4 if n==2 else 8)
            entries[k]=np.where(plan,h,2)[p.first:]
            for name,val in [('signal',plan),('accept',plan&np.isfinite(c))]:
                assert np.array_equal(sig[k+name],val[p.first:])
            for r,val in zip(('reference','shock','scale'),(a,z,robust(z))):
                assert np.allclose(sig[k+r],np.where(plan&(n<3),val,np.nan)[p.first:],equal_nan=True)
            assert np.all(sig[k+'anchor']==(224 if n in (1,2,5) else 440))
            assert np.all(sig[k+'weight']==1) and np.all(sig[k+'target']==np.inf)
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        steps={}
        for k,r in b.items():
            assert np.all(r['release']==r['day']+(4 if k in 'XRZ' else 8))
        for k,d in [('W','M'),('Y','J'),('A','T'),('B','U'),('C','V')]:
            compare(p,b[k],b[d],v[k])
            t=steps[k]=exposure(p,b[k],b[d])
            assert np.allclose(t[:,:2],v[k]['step'],atol=1.e-6,rtol=0)
            assert np.array_equal(t[:,2],v[k]['step_n'])
            if k in 'ABC':
                cash330(p,b[k],b[d],v[k])
                f,w,h=dict(A='XWH',B='RYI',C='ZYK')[k]
                equivalent(t,steps[w],v[k]['relative_step'])
                equivalent(exposure(p,b[k]),exposure(p,b[w]),v[k]['ordinary'])
                equivalent(exposure(p,b[k]),exposure(p,b[h]),v[k]['opposite'])
                outside(p,b[k],b[f],v[k]['skipped'])
                outside(p,b[f],b[k],v[k]['added'])
                early=earliest_net(b[k],p.split)-earliest_net(b[f],p.split)
                delta=sum(b[k]['net'])-sum(b[f]['net'])
                assert v[k]['frequent']==[early/100,(delta-early)/100]
    p.prove_pairs=prove
    return entries
