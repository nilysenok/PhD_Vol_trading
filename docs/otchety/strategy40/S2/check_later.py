"""Control calculations for S2, from round 72."""
from statistics import median
import numpy as np
from k12dev import NAMES


def verify72(p,sig):
    names=['LKOH','NVTK','TATN','SBER','VTBR','MOEX']
    members=[NAMES.index(key) for key in names]
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    market=np.log(p.market[:,2,3]/p.market[:,1,0])
    rows=[]
    for i in range(len(x)):
        selected={'A':[],'B':[],'C':[],'D':[]}
        if np.isfinite(p.close[i,members,1:3]).all() and np.isfinite(p.market[i,1:3]).all():
            h=rows[-60:]
            rows.append(i)
            if len(h)==60 and h[0]>=i-120 and (market[h]**2).sum()>0:
                def mad(j):
                    v=x[h,j]
                    return median(abs(v-median(v)))*1.4826
                scales={j:mad(j) for j in members}
                if min(scales.values())>0:
                    j=min(scales,key=lambda k:x[i,k]/scales[k])
                    if x[i,j]<-2*scales[j]:
                        selected['D']=[j]
                        diff=lambda k: np.linalg.norm(x[h,k]-x[h,j])
                        beta=lambda k: abs(np.dot(x[h,k]-x[h,j],market[h]))
                        same,opposite=(members[:3],members[3:]) if j in members[:3] else (members[3:],members[:3])
                        a=min([k for k in same if k!=j],key=diff)
                        b=min(opposite,key=beta)
                        for key,ids in zip('ABC',([a],[b],opposite)):
                            if x[i,j]<np.mean(x[i,ids]):
                                selected[key]=[j]+ids
        if i>=p.first:
            day=i-p.first
            for key,ids in selected.items():
                assert set(np.flatnonzero(sig[key+'accept'][day]))==set(ids)
                assert set(np.flatnonzero(sig[key+'signal'][day]))==set(ids or selected['D'])
                for n,j in enumerate(ids):
                    assert (sig[key+'shock'][day,j]<0)==(n==0)
                    assert sig[key+'weight'][day,j]==(1/3 if n and key=='C' else 1.)


def fill72(books,sig):
    for k in 'ABC':
        b=books[k]
        b=b[b['q']>0]
        assert np.array_equal(b['side'],-np.sign(sig[k+'shock'][b['day'],b['j']]))
        for r in b[b['side']==1]:
            match=books['D'][books['D']['day']==r['day']]
            assert len(match)==1 and r==match[0]


def verify73(p,sig):
    from check_signals import robust
    x=np.log(p.close[:,:,2]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    x[~np.isfinite(p.market[:,1:3]).all((1,2))]=np.nan
    s=robust(x)
    event=(s>0)&(x < -2*s)
    goal=np.sqrt(p.close[:,:,2]*p.open[:,:,1])
    for key in 'ABCD':
        for attr in ['signal','accept']:
            assert np.array_equal(sig[key+attr],event[p.first:])
        if key!='D':
            assert np.allclose(sig[key+'target'],goal[p.first:],equal_nan=True)


def verify74(p,sig):
    from check_signals import robust
    ref=p.open[:,:,1]
    x=np.log(p.close[:,:,5]/ref)
    x[~np.isfinite(p.close[:,:,1:6]).all(2)]=np.nan
    s=robust(x)
    e=(s>0)&(x < -2*s)
    for k in 'ABCD':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
    for d,j in zip(*np.nonzero(e[p.first:])):
        i=d+p.first
        r=ref[i,j]
        a,b,c,z,t=p.close[i,j,1:6]
        steps=[a/r,b/a,c/b,z/c]
        first=a<t<r and a<z<r and steps[0]<=min(steps[1:]+[t/z])
        stairs=r>a>b>c>z and t>z and min(steps)>np.sqrt(z/r)
        repeated=a<r and (b>a or c>a) and z<a and t<=z
        for key,ok in zip('ABCD',(first,stairs,repeated,True)):
            assert sig[key+'accept'][d,j]==ok


def verify75(p,sig):
    from check_signals import robust
    last=p.close[:,:,18]
    morning=p.close[:,:,1:7]
    opening=p.open[:,:,1]
    midday=p.open[:,:,17]
    center=np.sort(morning,axis=2)[:,:,2:4].mean(2)
    ok=np.isfinite(morning).all(2)
    a=np.where(ok,np.log(morning[:,:,5]/opening),np.nan)
    b=np.where(ok,np.log(last/center),np.nan)
    c=np.log(last/midday)-np.log(p.market[:,18,3]/p.market[:,17,0])[:,None]
    c[~np.isfinite(p.close[:,:,17])]=np.nan
    for keys,x,mask in zip(('AX','BY','CZ'),(a,b,c),
                            (last<np.sqrt(opening*morning[:,:,5]),p.close[:,:,12]>=center,last<midday)):
        s=robust(x)
        events=(s>0)&(x < -2*s)
        for k in keys:
            assert np.array_equal(sig[k+'signal'],events[p.first:])
            assert np.array_equal(sig[k+'accept'],(events&mask)[p.first:])


def verify76(p,sig):
    from check_signals import robust
    from pandas import Series
    ref=p.open[:,:,1]
    c=p.close[:,:,42]
    usable=np.isfinite(p.close[:,:,1:43]).sum(2)>=38
    x=np.where(usable,np.log(c/ref),np.nan)
    s=robust(x)
    e=(s>0)&(x < -2*s)
    e[p.first+1::2]=False
    e[-1]=False
    for k in 'ABD':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
        assert np.array_equal(e[p.first:],sig[k+'accept'])
    delayed=e[:-1] & (p.close[:-1,:,53]<np.sqrt(c*ref)[:-1])
    assert np.array_equal(sig['Caccept'][1:],delayed[p.first:])
    assert not sig['Csignal'][0].any()
    assert np.array_equal(sig['Csignal'][1:],e[p.first:-1])
    m=abs(np.log(p.market[:,49,3]/p.market[:,1,0]))
    p.hold=e & (p.close[:,:,49]<np.sqrt(ref*c))
    p.calm=np.zeros_like(e)
    for i in range(p.first,len(c)):
        hist=Series(m[i-40:i]).dropna().tail(20)
        if len(hist)==20 and m[i]<hist.median():
            p.calm[i]=p.hold[i]


def verify77(p,sig):
    from check_signals import robust
    base=p.open[:,:,1]
    c=p.close[:,:,2]
    z=p.close[:,:,3]
    x=np.log(c/base)
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    s=robust(x)
    e=(s>0)&(x < -2*s)&(z < np.sqrt(base*c))
    for k in 'ABCDTHN':
        assert np.array_equal(e[p.first:],sig[k+'signal'])
        use=e&(z>c) if k=='B' else e
        assert np.array_equal(use[p.first:],sig[k+'accept'])
        assert np.allclose(sig[k+'anchor'],(c if k=='B' else z*.999)[p.first:],equal_nan=True)


def route(p,i,j,mode,limit,k,cfg):
    if mode in ('shares','shares_cap','shares_once'):
        from fractions import Fraction
        e=p.close[i,j,45]
        o=p.open[i,j,k]
        if np.isnan(o):
            return k,np.nan,False,'no_open'
        if mode=='shares_once':
            return (k,e,True,'limit1') if e>p.low[i,j,k] else (k,np.nan,False,'expired')
        if Fraction(str(o))*200>Fraction(str(e))*201:
            return k,np.nan,False,'protected'
        return k,o,False,'market'
    if mode in ('night_limit','night_cancel','night_buy'):
        for t in (k,k+1):
            if not np.isfinite(p.open[i,j,t]):
                return t,np.nan,False,'no_open'
            if limit>p.low[i,j,t]:
                return t,limit,True,'limit'+str(1+t-k)
            if t==k and mode=='night_cancel' and not p.market[i,t,3]>=p.market[i,45,3]:
                return t,np.nan,False,'cancel'
        if mode=='night_buy':
            return k+2,p.open[i,j,k+2],False,'no_open'
        return k+1,np.nan,False,'expired'
    if mode in ('kept','refill'):
        if not np.isfinite(p.open[i,j,k]):
            return k,np.nan,False,'no_open'
        if p.low[i,j,k]<limit:
            return k,limit,True,'limit1'
        if mode=='kept' and p.close[i,j,k]**2>=limit*p.close[i-2,j,51]:
            return k,np.nan,False,'recovered'
        t=k+1
        if mode=='refill':
            px=p.high if cfg.upper else p.low
            past=[px[d,j,k]*p.volume[d,j,k] for d in range(i-40,i)
                  if np.isfinite(px[d,j,k]+p.close[d,j,-1])]
            while t<=6 and not 2*p.low[i,j,t-1]*p.volume[i,j,t-1]>=median(past[-20:]):
                t+=1
            if t>6:
                return k,np.nan,False,'thin'
        if not np.isfinite(p.open[i,j,t]):
            return t,np.nan,False,'no_open'
        if p.low[i,j,t]<limit:
            return t,limit,True,'limit2'
        return t,np.nan,False,'expired'
    if mode not in ('once','retry','withdraw','rest','null_retry','phase','depleted','follows'):
        return k,p.open[i,j,k],False,'no_open'
    if mode=='phase' and cfg.delay:
        return k,np.nan,False,'phase'
    periods=1 if mode=='once' else 2
    for ix in range(periods):
        t=k+ix
        if not np.isfinite(p.open[i,j,t]):
            return t,np.nan,False,'no_open'
        value=p.close[i,j,k]*.999 if ix and mode=='retry' else limit
        if mode!='null_retry' and value>p.low[i,j,t]:
            return t,value,True,'limit'+str(ix+1)
        if ix==0:
            lost=(p.close[i,j,k]*1.0022)**2>=p.open[i,j,1]*p.close[i,j,2]
            m=p.market[i,k,3]
            if mode=='phase' or (mode=='depleted' and lost) or (
                    mode=='follows' and (not np.isfinite(m) or m<p.market[i,2,3])):
                return k,np.nan,False,mode
        if ix==0 and mode=='withdraw':
            px=p.high if cfg.upper else p.low
            past=[px[d,j,k]*p.volume[d,j,k] for d in range(i-40,i)
                  if np.isfinite(px[d,j,k]) and np.isfinite(p.close[d,j,-1])]
            if p.low[i,j,k]*p.volume[i,j,k]*2<median(past[-20:]):
                return k,np.nan,False,'withdrawn'
    if mode.endswith('retry'):
        return k+2,p.open[i,j,k+2],False,'no_open'
    return k+periods-1,np.nan,False,'expired'


def verify78(p,sig):
    from check_signals import robust
    base=p.open[:,:,1]
    c,z=p.close[:,:,2],p.close[:,:,3]
    x=np.log(c/base)
    x[~np.isfinite(p.close[:,:,1])]=np.nan
    s=robust(x)
    mask=(s>0)&(x < -2*s)&(z<np.sqrt(base*c))
    for k in 'ABCDT':
        assert np.array_equal(mask[p.first:],sig[k+'signal'])
    for d,j in zip(*np.nonzero(mask[p.first:])):
        i=d+p.first
        hist=[p.volume[t,j,4]*p.low[t,j,4] for t in range(i-40,i)
              if np.isfinite(p.close[t,j,4]+p.close[t,j,53])]
        cash=min(10000000/17,median(hist[-20:])/10) if len(hist)>=20 else 0
        ratio=np.sqrt(base[i,j]*c[i,j])/z[i,j] * 9988/10000 * 1999/2001
        for k,r in zip('ABCDT',(ratio>1.0012,ratio>1,(ratio/1.0012-1)*cash>2000,True,True)):
            assert sig[k+'accept'][d,j]==r


def same(books,pairs):
    for k,v in pairs:
        mask=books[k]['q']>0
        assert np.array_equal(books[k][mask],books[v][mask])


def verify79(p,sig):
    from check_signals import robust
    base=p.open[:,:,1]
    c=p.close[:,:,3]
    market=p.market[:,3,3]/p.market[:,1,0]
    x=np.log(c/base)-np.log(market[:,None])
    x[~np.isfinite(p.close[:,:,1:4]).all(2)]=np.nan
    x[~np.isfinite(p.market[:,1:4]).all((1,2))]=np.nan
    s=robust(x)
    mask=((s>0)&(x < -2*s))[p.first:]
    for k in 'ABCD':
        for field in ('signal','accept'):
            assert np.array_equal(mask,sig[k+field])
        assert np.allclose(sig[k+'anchor'],c[p.first:],equal_nan=True)
    assert np.allclose(sig['Atarget'][mask],(base*market[:,None])[p.first:][mask])


def verify80(p,sig):
    from check_signals import robust
    idx=np.log(p.market[:,3,3]/p.market[:,1,0])
    x=np.log(p.close[:,:,3]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1:4]).all(2)]=np.nan
    x[~np.isfinite(p.market[:,1:4]).all((1,2))]=np.nan
    y=x-idx[:,None]
    u,v=robust(x),robust(y)
    for d in range(len(p.days)):
        i=p.first+d
        votes={}
        for j in range(len(NAMES)):
            if not (u[i,j]>0 and v[i,j]>0):
                continue
            a,b=-x[i,j]/u[i,j],-y[i,j]/v[i,j]
            if not (a>2 or b>2):
                continue
            hist=[p.volume[t,j,4]*p.low[t,j,4] for t in range(i-40,i)
                  if np.isfinite(p.close[t,j,4]+p.close[t,j,53])]
            if len(hist)>=20:
                votes[j]=(int(a>2)+int(b>2),max(a,b),median(hist[-20:]))
        for k in 'ABCDE':
            assert list(np.flatnonzero(sig[k+'signal'][d]))==list(votes)
            assert np.array_equal(sig[k+'accept'][d],sig[k+'weight'][d]>0)
        if votes:
            top=max(votes,key=lambda j:(int(votes[j][1]),votes[j][2]))
            lead=max(votes,key=lambda j:votes[j][1])
            for j in range(len(NAMES)):
                w=votes.get(j,(0,))[0]/sum(it[0] for it in votes.values())
                weights=(j==top,int(j in votes)/len(votes),j==lead if idx[i]<0 else w,w,j in votes)
                assert all(sig[k+'weight'][d,j]==a for k,a in zip('ABCDE',weights))


def histturn(p,i,j,k):
    vals=[p.volume[t,j,k]*p.low[t,j,k] for t in range(i-40,i)
          if np.isfinite(p.close[t,j,k]+p.close[t,j,-1])]
    return median(vals[-20:]) if len(vals)>=20 else None


def verify81(p,sig):
    from check_signals import robust
    x=np.log(p.close[:,:,3]/p.open[:,:,1])
    x[~np.isfinite(p.close[:,:,1:4]).all(2)]=np.nan
    x[~np.isfinite(p.market[:,1:4]).all((1,2))]=np.nan
    scale=robust(x)
    e=((scale>0)&(x < -2*scale))[p.first:]
    for k in 'ABCD':
        assert np.array_equal(e,sig[k+'signal'])
        if k!='B':
            assert np.array_equal(e,sig[k+'accept'])
    for d,j in zip(*np.nonzero(e)):
        a,b=[histturn(p,d+p.first,j,t) for t in (4,19)]
        w=min(1,b/a) if a and b else 0
        assert w==sig['Bweight'][d,j] and sig['Baccept'][d,j]==(w>0)
        group=next((v.split() for v in ['VTBR SBER','IRAO OGKB HYDR','TATN LKOH NVTK','RTKM MTSS']
                    if NAMES[j] in v.split()),[NAMES[j]])
        assert sig['Cweight'][d,j]==1/sum(e[d,NAMES.index(h)] for h in group)
