"""K706. All history windows are indexed on the original issuer axis."""
import numpy as np
from hashlib import sha256
from .queue687 import H

FLAGS='CPMBLD'
CODES='vZ'+FLAGS


def mean22(x):
    if len(x)!=22:
        return np.nan
    a=0.
    for y in x:
        a+=float(y)
    return a/22.


def data(panel,names):
    series={}
    peers={}
    for name in names:
        df=panel[panel.ticker==name]
        d=df.date.to_numpy('datetime64[D]')
        x=df.rv.to_numpy(float).copy()
        if not (np.isfinite(x).all() and (x>=0.).all() and (d[1:]>d[:-1]).all()):
            raise ValueError('raw')
        if name=='IRAO':
            x[d==np.datetime64('2015-01-20')]=np.nan
        # end[j] uses rows [j-22,j). No sliding subtraction.
        end=np.full(len(x)+1,np.nan)
        for j in range(22,len(x)+1):
            end[j]=mean22(x[j-22:j])
        ratio=np.full(len(x),np.nan)
        for j in range(44,len(x)):
            q=end[j-22]
            if q>0:
                ratio[j]=x[j]/q
        series[name]=(d,x,ratio,end)
        peers[name]=dict(zip(d,ratio))
    return series,peers


def features(y,x,p):
    top=np.sort(x)[-3:]
    if (len(p)!=16 or len(y)!=23 or len(x)!=22 or not np.isfinite(y).all()
        or not np.isfinite(p).all() or not np.isfinite(x).all() or top[0]<=0.):
        return None
    low=((p>2.)&(p<=4.)).sum()
    high=((p>4.)&(p<=8.)).sum()
    c=y[-1]>np.median(y[:-1])
    fl=[c,low>high,top[2]>2.*top[1],(p>4.).any(),top[2]>4.,top[1]>2.*top[0]]
    bands=[low+high==0,low==high and low>0,high>low,low>high,(p>8.).any()]
    return fl,bands


def query(state,names,name,s,xp):
    series,peers=state
    d,x,r,end=series[name]
    if xp.shape!=(len(s),3) or not np.isfinite(xp).all() or not (xp>0.).all():
        raise ValueError('xp')
    codes=np.zeros((len(s),3,len(CODES)),dtype='u1')
    bands=np.zeros((len(s),3,5),dtype='u1')
    scale=np.full((len(s),3),np.nan)
    for t,k in enumerate(d.searchsorted(s)):
        for j,h in enumerate(H):
            if k+h>=44:
                q=end[k+h-22]
                if q>0.:
                    scale[t,j]=q
        if k<66:
            continue
        p=np.array([peers[n].get(d[k-1],np.nan) for n in names if n!=name])
        f=features(x[k-23:k],r[k-22:k],p)
        if f is None:
            continue
        for j,q in enumerate(scale[t]):
            if q>0.:
                codes[t,j]=[1,xp[t,j]/q>1.,*f[0]]
                bands[t,j]=f[1]
    return scale,codes,bands



def coverage(codes,bands,pair):
    valid=codes[:,0].astype(bool)
    if not (pair&valid).any() or not (bands[:,:4].sum(1)==valid).all():
        raise ValueError('unsupported group')
    return dict(requests=len(pair),valid=valid.sum(),pairs=pair.sum(),usable=(valid&pair).sum(),
                **dict(zip(CODES[1:],codes[:,1:].sum(0))),
                **dict(zip(('empty','tied','upper','lower','above8'),bands.sum(0))),
                sha256=sha256(codes.tobytes(order='C')).hexdigest())


def check_triples(days,v,q,codes,y):
    # Only for diagnostics after expiry. This table never determines eligibility.
    seen={}
    good={}
    for j,h in enumerate(H):
        for t in np.flatnonzero(~np.isnat(v[:,j])):
            date=v[t,j]
            if days[t]>=date:
                raise ValueError('order')
            a=q[t,j]
            mark=None if y is None else (y[t,j],y[t,j]>4.*a)
            if np.isfinite(a):
                if seen.setdefault(date,(a,mark))!=(a,mark):
                    raise ValueError('event')
            if codes[t,j,0]:
                if date not in seen:
                    raise ValueError('missing scale')
                group=good.setdefault(date,{})
                if h in group:
                    raise ValueError('duplicate')
                group[h]=days[t]
    n=events=0
    for date,group in good.items():
        if len(group)==3:
            assert group[22]<group[5]<group[1]<date
            n+=1
            if y is not None:
                events+=int(seen[date][1][1])
    return dict(n=n,events=events)


def summarize(cols):
    event=cols['event']
    R=cols['R']
    return dict(N0=(~event).sum(),N1=event.sum(),S0=R[~event].sum(),S1=(R[event]-4.).sum())


def contrast(rows,flag,target):
    # Equal weight per eligible observation. Individual strata have separate intercepts.
    names=set()
    names2=set()
    dates=[set(),set()]
    raised=[set(),set()]
    cells=cells2=0
    num=weight=0.
    for name,q in rows:
        mask={'c':~q['event'],'m':q['event'],'p':np.ones(len(q),bool)}[target]
        y={'c':q['R'],'m':q['R']-4.,'p':q['event']}[target]
        pieces=[mask&(q[flag]==i) for i in [0,1]]
        a,b=[int(x.sum()) for x in pieces]
        if min(a,b)==0:
            continue
        w=a*b/(a+b)
        num+=w*(y[pieces[1]].mean()-y[pieces[0]].mean())
        weight+=w
        cells+=1
        names.add(name)
        if min(a,b)>=2:
            cells2+=1
            names2.add(name)
        for k,m in enumerate(pieces):
            dates[k].update(q['date'][m])
            raised[k].update(q['date'][m&q['event']])
    value=num/weight if weight else np.nan
    l,r=map(len,dates)
    a,b=map(len,raised)
    return dict(delta=value,weight=weight,cells=cells,names=len(names),cells2=cells2,
                names2=len(names2),v0=l,v1=r,e0=a,e1=b,
                passed=bool(value>1.e-10 and len(names2)>=9 and min(l,r)>=5
                            and (target!='p' or min(a,b)>=5)))


def derive(key,parts,out):
    ordinary=events=0
    dates=set()
    rows=[]
    for name,q in parts.items():
        ordinary+=(~q['event']).sum()
        events+=q['event'].sum()
        dates.update(q['date'][q['event']])
        for z in range(2):
            subset=q[q['Z']==z]
            rows.append((name,subset))
            for flag in FLAGS:
                direct=0.
                for code in (0,1):
                    a=subset[subset[flag]==code]
                    stats=summarize(a)
                    direct+=stats['S0']+stats['S1']+4*stats['N1']
                    out['counts'].append(dict(**key,ticker=name,Z=z,flag=flag,value=code,**stats))
                np.testing.assert_allclose(direct,subset['R'].sum(),atol=1.e-10,rtol=1.e-10)
    out['annual'].append(dict(**key,ordinary=ordinary,events=events,dates=len(dates),usable=ordinary+events))
    for flag in FLAGS:
        for target in 'cpm':
            out['contrasts'].append(dict(**key,flag=flag,target=target,**contrast(rows,flag,target)))
