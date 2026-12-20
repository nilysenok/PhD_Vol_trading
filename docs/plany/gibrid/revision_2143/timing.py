"""When, how often and by how much? Analysis of previously sealed releases only."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .contrast import SOURCE,put
from ..fundamental_2133 import inputs,extend,release,verify_effects
from ..waves_1634 import bank
from ..waves_884.stress import blocks

CORE=('L_J','1281','1445','DYN842_D','DYN842_J')
BANDS=('covariance','frequency','tail_extra','rescaled','gain','weighted2')


def cases():
    lock=verify_effects._seal()
    db,data=inputs.build()
    root=bank.OLD/'results6'
    for name in ('LOCK.json','TRAIN.json'):
        assert bank.ref.digest(root/name)==bank.read(root/'RECEIPT.json')['outputs'][name]
    training=bank.read(root/'TRAIN.json')
    old=bank.read(root/'LOCK.json')
    with np.load(SOURCE/'result/parameters.npz',allow_pickle=False) as reg:
        for tag,year in [('full',2016),('T2019',2018)]:
            k=tag+'_'+str(year)
            b,x,*_=data[k][0]
            z=extend.extend(b,x,1,0)
            p={i:b[...,None]*np.exp(np.einsum('tij,hj->tih',z,reg[k+'_'+i])) for i in ('2142','2134')}
            for h in (1,5,22):
                key=k+'_'+str(h)
                d=db[key]
                y=d['y']
                assert release.HASH(y)==lock[key]['labels']==old[key]['labels']
                assert release.HASH(d['v'].astype('int64'))==lock[key]['dates']
                keep=y>0
                assert (keep.min(1)==keep.max(1)).all()
                ok=keep[:,0]
                assert np.all(d['v'][ok]==d['v'][ok,:1]) and (np.diff(d['v'][ok,0].astype(int))>0).all()
                controls=dict(zip(bank.N,d['V']))
                controls.update({'1281':d['K'],'1445':d['J']})
                f={i:v[:,:,h-1] for i,v in p.items()}
                for i,v in f.items():
                    assert release.HASH(v)==lock[key]['forecasts'][i]
                a,bx=bank.sixth.features(d['C'])
                for num in (1391,1431):
                    j=num-1384
                    w=training[key]['coef'][j]
                    q=d['K']*np.exp(w[0]*a[j]+w[1]*bx[j])
                    assert release.HASH(q)==old[key]['forecasts'][str(num)]
                    controls[str(num)]=q
                pairs=[]
                for test in ('2142','2134'):
                    for name in (*CORE,'1391','1431'):
                        pairs.append((test,name,f[test][ok],controls[name][ok]))
                pairs.append(('2142','2134',f['2142'][ok],f['2134'][ok]))
                yield year,h,d['s'][ok],y[ok],controls['L_J'][ok],pairs


def bregman(y,f,k):
    def phi(v):
        return 1-np.log(np.maximum(v,k))-v/np.maximum(v,k)
    return phi(y)-phi(f)+(y-f)/np.maximum(f,k)


def blocked(r,u,group):
    # Residualise both variables by common stratum and instrument.
    result=[]
    for i in range(17):
        _,j=np.unique(group[:,i],return_inverse=True)
        a,b=r[:,i],u[:,i]
        result.append((a*b).mean()-(np.bincount(j,a)*np.bincount(j,b)/np.bincount(j)).sum()/len(j))
    return np.mean(result)


def statistics(r,u,tail,weighted,w):
    # Each row of w is a common draw on all instruments.
    def avg(a):
        return np.dot(w,a)
    def score(a):
        return a.mean(1)
    z=np.log1p(-u)
    ru=r*u
    gain=score(avg(ru+z))
    er,eu=avg(r),avg(u)
    timing=score(avg(ru)-er*eu)
    freq=score(avg(tail*u)-avg(tail)*eu)
    extra=score(avg((ru+z)*tail)-avg(r*tail)*eu-avg(tail)*avg(z))
    optimal=gain+score(np.log(er/avg(r*(1-u)))-avg(ru))
    return np.stack([timing,freq,extra,optimal,gain,score(avg(weighted))],axis=1)


def analyse(year,h,s,y,lj,test,base,B,A,weights):
    r=y/A
    u=1-A/B
    z=np.log1p(-u)
    g=r*u+z
    true=y/A-1-np.log(y/A)-(y/B-1-np.log(y/B))
    assert np.max(abs(g-true))<1.e-11
    tail=y>2*lj
    mechanical=np.mean(r.mean(0)*u.mean(0)+np.log1p(-u.mean(0)))
    dispersion=np.log1p(-u.mean(0)).mean()-z.mean()
    timing=np.mean((r-r.mean(0))*(u-u.mean(0)))
    assert abs(g.mean()-mechanical+dispersion-timing)<1.e-12 and dispersion>=-1.e-14
    shuffle=np.mean((tail*r).mean(0)*u.mean(0)+tail.mean(0)*z.mean(0))
    n=tail.sum(0)
    rank=rankdata(u,axis=0)
    auc=((rank*tail).sum(0)-n*(n+1)/2)/(n*(len(y)-n))
    weighted=[bregman(y/lj,A/lj,k)-bregman(y/lj,B/lj,k) for k in (1.,2.)]
    key=dict(year=year,h=h,test=test,base=base)
    row=dict(**key,gain=g.mean(),mechanical=mechanical,dispersion=dispersion,timing=timing,
             tail=(g*tail).mean(),tail_shuffle=shuffle,other=(g*~tail).mean(),
             tw1=weighted[0].mean(),tw2=weighted[1].mean(),auc=auc.mean())
    month=np.broadcast_to(s.astype('datetime64[M]').astype(int)[:,None],r.shape)
    risk=np.floor((rankdata(A,axis=0)-1)*4/len(A)).astype(int)
    a=r-r.mean(0)
    b=u-u.mean(0)
    common=(a.mean(1)*b.mean(1)).mean()
    cap=(np.sort(a,axis=0)*np.sort(b,axis=0)).mean()
    assert timing<=cap+1.e-12
    power=np.array([np.mean(np.roll(b,i,axis=0)*a) for i in range(len(b))])
    assert abs(power.mean())<1.e-12
    calc=[statistics(r,u,tail,weighted[1],w) for w in weights]
    now=calc[0][0]
    assert abs(now[0]-timing)+abs(now[2]+shuffle-row['tail'])<1.e-12
    def q(t):
        return t-1.-np.log(t)
    best=g.mean()+np.mean(q((y/B).mean(0))-q(r.mean(0)))
    assert abs(now[3]-best)<1.e-12
    diag=dict(**key,rescaled=best,common=common,relative=timing-common,
              within_month=blocked(r,u,month),within_risk=blocked(r,u,risk),
              within_both=blocked(r,u,month*4+risk),frequency=now[1],tail_extra=now[2],
              cap=cap,top_shifts=int((power>=power[0]-1.e-12).sum()),shifts=len(b),
              above=(B>A).mean(),ratio=np.exp(np.log(B/A).mean()),
              false_cost=np.mean(np.maximum(-g,0)*(B>A)*(y<=A)))
    return row,diag,calc


def run(write):
    core,extra,details,bands=[],[],[],[]
    rng=np.random.default_rng(2143001)
    for year,h,s,y,lj,pairs in cases():
        counts=[np.ones((1,len(y)))/len(y)]+[blocks(len(y),l,rng)/len(y) for l in (5,22,44)]
        stats=[]
        for test,base,B,A in pairs:
            row,diag,calc=analyse(year,h,s,y,lj,test,base,B,A,counts)
            (core if base not in ('1391','1431') else extra).append(row)
            details.append(diag)
            stats.append(calc)
        est=np.concatenate([c[0] for c in stats],axis=1)[0]
        for j,l in enumerate((5,22,44),1):
            delta=np.concatenate([c[j] for c in stats],axis=1)-est
            sd=delta.std(0,ddof=1)
            assert sd.min()>0.
            z=np.quantile((abs(delta)/sd).max(1),1-.05/18,method='higher')
            lo,hi=np.quantile(delta,[.025,.975],axis=0)
            for i,(v,se) in enumerate(zip(est,sd)):
                test,base=pairs[i//len(BANDS)][:2]
                bands.append(dict(year=year,h=h,test=test,base=base,length=l,metric=BANDS[i%len(BANDS)],
                                  value=v,point_low=v+lo[i],point_high=v+hi[i],low=v-z*se,high=v+z*se))
    for name,rows in [('timing',core),('leaders',extra),('within',details),('time_bands',bands)]:
        table=pd.DataFrame(rows)
        if name!='time_bands':
            print(table.query('h==22 and test=="2142"').to_string(index=False))
        put(name,table,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
