"""Historical close observations only, within two frozen A558 prefixes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import parts522
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import NAMES,ENDS,START
from ..series_844_883.run import ref, require
from . import rawcheck

HERE=Path(__file__).resolve().parent
SOURCES=HERE.parent/'g006/parts/a558/sources.csv'
CACHE={}


def extract(bars,name):
    stamps=bars.timestamp
    if stamps.empty or stamps.isna().any() or stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError('DATES')
    closes=bars.close.to_numpy(dtype=float)
    require(np.isfinite(closes).all() and (closes>0).all(),'CLOSE')
    dates=stamps.to_numpy(dtype='datetime64[D]')
    days,begin=np.unique(dates,return_index=True)
    minute=((stamps-stamps.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
    pos=(minute>=600)&(minute<=1100)
    require((minute[pos]%10==0).all(),'OFF GRID')
    raw=np.r_[0.,np.log(closes[1:]/closes[:-1])]
    count=np.zeros(50)
    totals=np.zeros(50)
    u=(np.arange(50)-24.5)/25
    shifted=np.roll(u,-17)
    grid=np.array([u,u*u,shifted,shifted**2,np.arange(50)>=40])
    out=np.zeros((len(days),16))
    for k,(first,end) in enumerate(zip(begin,np.r_[begin[1:],len(dates)])):
        day=days[k]
        if day<START or (name=='IRAO' and day==np.datetime64('2015-01-20')):
            continue
        moves=raw[first:end]
        total=(moves**2).sum()
        out[k,:2]=total,moves[0]**2/total if total else 0
        m=minute[first:end]
        valid=(m[1:]<=1100)&(m[:-1]>=600)&(np.diff(m)==10)
        slot=((m[1:][valid]-610)/10).astype(int)
        rr=moves[1:][valid]
        n=len(slot)
        energy=rr**2
        e=energy.sum()
        out[k,2]=n/50
        if e>0 and total>0 and n:
            q=energy/e
            out[k,3:9]=(e/total,q[rr<0].sum(),q.max(),(q**2).sum(),rr.sum()/np.sqrt(n*e),
                        (rr[1:]*rr[:-1])[np.diff(slot)==1].sum()/e)
            b=grid[:,slot]
            out[k,[9,10,11,12,14]]=((b-b.mean(1)[:,None])*q).sum(1)
            if np.all(count[slot]>=5) and np.all(totals[slot]>0):
                d=count[slot]/totals[slot]
                out[k,13]=np.sum((d/d.mean()-1)*q)
                out[k,15]=n>=10
        count[slot]+=1
        totals[slot]+=energy
    return days[days>=START],out[days>=START]


def project(days,out,s):
    j=days.searchsorted(s)-1
    data=np.zeros((len(s),21))
    ok=np.flatnonzero(j>=23)
    if not len(ok):
        return data
    stamp=j[ok]
    past=out[stamp[:,None]-np.arange(1,24),0]
    valid=(out[stamp,15]>0)&(past>0).all(1)
    rows=ok[valid]
    ix=stamp[valid]
    a=past[valid]
    require(np.all(days[ix]<s[rows]),'CURRENT_DAY')
    data[rows,:16]=out[ix]
    data[rows,16:]=np.column_stack([a[:,:5].mean(1),a[:,:22].mean(1),a[:,0],
                        np.log(a[:,0]/a[:,1:6].mean(1)),(s[rows]-days[ix]).astype(int)-1])
    return data


def augment(tag,x,s):
    a=np.stack([project(*CACHE[tag][n],s) for n in NAMES],axis=1)
    fields=[f'z{i}' for i in range(16)]+['r5','r22','lag','pre','age']
    return {**x,**{name:a[:,:,i] for i,name in enumerate(fields)}}


def check_pair(d,a,b):
    np.testing.assert_array_equal(d,b[0])
    np.testing.assert_array_equal(a[:,15],b[1][:,15])
    np.testing.assert_allclose(a,b[1],atol=1e-10,rtol=0)


def material():
    for path in [HERE/'BARS.md',HERE/'bars.py',HERE/'rawcheck.py',SOURCES,Path(parts522.__file__)]:
        ref.frozen(path)
    records=pd.read_csv(SOURCES).set_index(['end','ticker'],verify_integrity=True)
    details={}
    for tag,end in ENDS.items():
        store=CACHE[tag]={}
        peak=0.
        for name in NAMES:
            row=records.loc[(end,name)]
            bars=parts522.read(name,end)
            require(len(bars)==row.rows and parts522.digest(bars)==row.sha256,'SOURCE_'+name)
            require(bars.timestamp.max().normalize()<=pd.Timestamp(end),'ENDPOINT')
            d,z=extract(bars,name)
            other=rawcheck.extract(bars,name)
            check_pair(d,z,other)
            peak=max(peak,float(abs(z-other[1]).max()))
            require(np.isfinite(z).all(),'FINITE')
            cut=d[len(d)//2]
            before=bars.timestamp<pd.Timestamp(cut)
            short=bars.loc[before].copy()
            poison=bars.copy()
            poison.loc[~before,'close']*=1.234
            for body in (short,poison):
                u,r=extract(body,name)
                check_pair(d[d<cut],z[d<cut],(u[u<cut],r[u<cut]))
            if tag!='full':
                a,b=CACHE['full'][name]
                check_pair(a,b,(d[:len(a)],z[:len(a)]))
            store[name]=d,z
        axis=np.unique(np.concatenate([v[0] for v in store.values()]))
        features=np.stack([project(*store[n],axis) for n in NAMES],axis=1)
        support={}
        for y in range(2015,int(end[:4])+1):
            segment=features[(axis>=np.datetime64(str(y)+'-01-01'))&(axis<np.datetime64(str(y+1)+'-01-01'))]
            ready=segment[:,:,15]>0
            counts=ready.sum(0)
            rank=int(np.linalg.matrix_rank(segment[ready][:,9:14]))
            support[str(y)]=dict(names=dict(zip(NAMES,counts.tolist())),requests=int(ready.size),
                                 available=int(ready.sum()),rank=rank)
            require(counts.min()>=22 and (y!=2015 or rank==5),'SUPPORT_'+str(y))
        details[tag]=dict(years=support,peak=peak)
    return dict(coverage=details,manifest=ref.digest(SOURCES),quality=0)


def prepare(folder):
    expected=HERE/'SUPPORT.json'
    ref.frozen(expected)
    result=material()
    require(result==json.loads(expected.read_text()),'SUPPORT_CHANGED')
    ref.store(folder/'SUPPORT.json',result)


if __name__=='__main__':
    report=material()
    ref.store(HERE/'SUPPORT.json',report)
    for tag,x in report['coverage'].items():
        print(tag,x['peak'],[(k,v['available'],v['requests'],v['rank']) for k,v in x['years'].items()])
