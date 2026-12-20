"""One independent expansion of the signed calendar for each role."""
from collections import Counter
import json
from functools import lru_cache
from math import log,fsum
import numpy as np
import pandas as pd

from candidate.agreement import part
from candidate.numbers import near
from conditional.schedule05 import address
from r05_adapter import require
from s506.schema import scale
from s507.codec import decode,stamp
from s507.schema import REASONS,BAN,HEIGHTS

LEGS='closing gap pre_open hit next_bar last queue holding'.split()
AUX='same_p same_o prev_minutes gap_minutes opening_minutes hit_minutes wait_minutes hold_minutes visited missed'.split()
COV='r_move from_r j r j5 above after_j noon after_noon no7'.split()
LEVELS=dict(A='W',AJ='W',AR='WR',A2='J')
PIVOTS=dict(B='T',BR='TR',B2='P')


def minutes(a,b):
    return (b-a).total_seconds()/60


def derive(f,d,p,at47,end,paid,book):
    k=book.removeprefix('E_')
    j=f.visit(LEVELS.get(k,'U')).j
    e=f.previous[0]
    close=end+pd.Timedelta(minutes=10)
    core=pd.Timestamp(address(e,48))
    opening=pd.Timestamp(d)+pd.Timedelta(microseconds=f.first_time)
    slot=pd.Timestamp(address(d,1))
    require(core<=close<=opening<=slot and 1<=j<=5,'decision time')
    prior=float(f.prior[0].close)
    hit=float(f.closes[j-1])
    c6=float(f.closes[-1])
    first,one=map(float,f.opening)
    levels=[at47,prior,first,one,hit,float(f.closes[j]),c6]
    moves=[log(y/x) for x,y in zip(levels,levels[1:])]
    near(fsum(moves[1:]),log(c6/prior))
    times=10*(6-j)
    near(times,minutes(address(d,j+1),address(d,7)))
    r=left=right=None
    if k in PIVOTS:
        r=f.visit(PIVOTS[k]).j
        require(1<r<j,'recovery timing')
        value=float(f.closes[r-1])
        left=log(value/one)
        right=log(hit/value)
        near(left+right,moves[3])
    bits=f.visit(LEVELS.get(k,'U')).above
    skipped=int(np.busday_count(e,d))-1
    return dict(zip(LEGS,moves),prior=prior,c6=c6,early=int(f.early),paid=paid,
        same_p=int(at47==prior),same_o=int(first==one),
        shift=int(scale(p,d)!=scale(p,e)),skip=int(skipped>0),weekend=int((d-e).days>skipped+1),
        prev_minutes=minutes(core,close),gap_minutes=minutes(close,opening),
        opening_minutes=minutes(opening,slot),hit_minutes=times,j=j,r=r,j5=int(j==5),
        above=bin(bits).count('1'),after_j=bin(bits>>j).count('1'),r_move=left,from_r=right)


def values(f,axis):
    """Report each window separately, including a date present without an own core."""
    z={}
    for k,w in zip(('w','m','wr','mr'),f.windows):
        z[k+'_days']=len(w.dates)
        z[k+'_no_own']=sum(d not in axis for d in w.dates)
        z[k+'_no_core']=sum(n==0 for n in w.cores)
        z[k+'_short']=sum(0<n<47 for n in w.cores)
        z[k+'_empty']=int(not w.dates)
    for k,a,b in [('w',f.windows[0],f.windows[2]),('m',f.windows[1],f.windows[3])]:
        z[k+'_same']=int(bool(a.dates) and a.dates==b.dates)
        z[k+'_replaced']=len(set(a.dates)-set(b.dates))
        z[k+'_shift']=len([d for d in b.dates if a.dates and d>a.dates[-1]])
        x,y=a.prices,b.prices
        z[k+'_paired']=int(bool(x and y))
        for name in ('high','low','close','pivot','hi0','hi1','lo0','lo1','end'):
            z[k+'_new_'+name]=int(bool(x and y and getattr(x,name)!=getattr(y,name)))
        for name in ('hi0','hi1','lo0','lo1','end'):
            z[k+'_lost_'+name]=int(bool(x and y and getattr(x,name)<axis[b.dates[0]][0]))
    return z


def calendar(ctx,positions):
    full={}
    for p,b in positions.groupby('ticker',sort=False):
        first,counts=np.unique(b.den.to_numpy(),return_counts=True)
        dates=pd.DatetimeIndex(first).date
        axis=pd.DatetimeIndex(b.vremya)
        paid=b.groupby('den')['div'].max().gt(0)
        full[p]=({d:(int(i),int(i+n-1),int(v)) for d,i,n,v in
            zip(dates,np.cumsum(counts)-counts,counts,paid)},axis,b.close.to_numpy(),
            set(axis[b.zapret_div.to_numpy(bool)]))
    rows=[]
    ready={}
    for p in set(ctx.ticker)-set(full):
        full[p]=({},pd.DatetimeIndex([]),np.array([]),set())
    @lru_cache(maxsize=256)
    def read(raw,ban):
        return decode(raw,() if ban else tuple(json.loads(raw)[-1]))
    for a in ctx.itertuples():
        d,p=stamp(a.date),a.ticker
        dates,axis,close,bans=full[p]
        ban=address(d,6) in bans
        s=read(a.facts,ban)
        f=s.f
        require(bool(f.missing&BAN)==ban,'ban at six')
        if not f.missing:
            e=f.previous[0]
            i=axis.get_loc(address(e,47))
            end=f.prior[0].end
            require(i<=end==dates[e][1] and axis[dates[d][0]]==pd.Timestamp(d)+
                    pd.Timedelta(microseconds=f.first_time),'last and first observations')
            near(close[end],float(f.prior[0].close))
            ready[d,p]=(f,d,p,float(close[i]),axis[end],dates[d][2])
        rows.append(dict(part=part(a.date),ticker=p,mask=f.missing,n=1,early=int(f.early),
            prior_missing=sum(k not in dates for k in f.previous),own_short=int(len(f.own)<2),
            weekend_own=int(any(x.weekday()>4 for x in f.own)),observed=int(d in dates),
            seven=int(address(d,7) in axis),eight=int(address(d,8) in axis),ban=int(ban),
            zero=int(bool(f.zero)),complete=int(f.complete),diff_price=int(a.diff_price),
            diff_levels=int(a.diff_levels),diff_cross=int(a.diff_cross),diff_old=int(a.diff_old),
            diff_ready=int(a.diff_ready),**values(f,dates)))
    df=pd.DataFrame(rows)
    windows=df.drop(columns=['mask']).groupby(['part','ticker']).sum().reset_index()
    masks=df.groupby(['part','mask']).size().rename('n').reset_index()
    require(len(windows)==34 and len(df)==windows.n.sum()==masks.n.sum()==31042,'input grid')
    losses=[]
    for region,r in df.groupby('part'):
        for i,k in enumerate(REASONS):
            denied=(r['mask']&(1<<i))>0
            remaining=(r['mask']&((1<<i)-1))==0
            losses.append((region,k,i,len(r),denied.sum(),(remaining&denied).sum(),(remaining&~denied).sum()))
    require(len(ready)==sum(q[-1] for q in losses if q[1]=='ban'),'missing decisions')
    return dict(windows=windows,barriers=pd.concat([masks,pd.DataFrame(losses,columns=
                'part cause step total failures lost left'.split())],ignore_index=True)),ready


def profiles(signals):
    counts=Counter()
    for (d,p),s in signals.items():
        f=s.f
        if not f.levels:
            continue
        def put(k,*x):
            counts[part(str(d)),k,json.dumps(x,separators=(',',':'))]+=1
        u,w,t,m,wr,tr,mr,h,prior=f.levels
        x=f.closes
        for key,z in zip(HEIGHTS,f.touches):
            j=z.j
            put('time_'+key,z.native,z.opened,len(z.earlier),z.earlier.count(1),j,z.first_run,
                z.last_run,z.repeated,z.q,10*(6-j) if j else None)
            for field,bits in zip(('low','close','high'),(z.low,z.above,z.high)):
                put(field+'_'+key,bin(bits).count('1'),bin(bits>>j).count('1') if j else None)
        for k,r,i in [('A','AR',0),('B','BR',0),('C','CR',1)]:
            j=ord(k)-65
            old,status=f.old[j]
            hit=k in s.flags
            put('change_'+k,len(f.windows[i].dates),f.windows[i].dates==f.windows[i+2].dates,
                f.levels[1+j]==f.levels[4+j],hit,r in s.flags,
                old==f.levels[1+j] if old is not None else None,status)
        a=f.visit('W')
        q=f.visit('U')
        put('A',(w>u)-(w<u),a.opened,a.j,a.j in range(1,6) and x[a.j]>w,x[-1]>w,a.q)
        j=q.j
        r=f.visit('T').j
        put('B',q.q,t<u,x[0]<=t,j,r,0<r<j,
            all(c>t for c in x[r:j-1]) if 0<r<j else None,'B' in s.flags,'BY' in s.flags)
        put('C',q.q,m<=u,j,x[j-1]>m if j else None,all(c>m for c in x[j:]) if 0<j<6 else None,
            f.visit('M').j,x[-1]>m)
        put('CR',len(f.windows[3].dates),mr<=u,'CR' in s.flags,'C2' in s.flags)
        put('BR_B2','BR' in s.flags,'B2' in s.flags)
        put('abc',*(v in s.flags for v in 'ABC'),bool(f.missing&BAN))
    return pd.DataFrame([(*k,n) for k,n in sorted(counts.items())],columns=['part','key','value','n'])
