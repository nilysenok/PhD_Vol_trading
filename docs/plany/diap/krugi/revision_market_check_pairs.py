"""Independent overlap of half-open risk intervals and all66 pair covariances."""
import itertools,math
import pandas as pd
from revision_market_check_core import END,day
L=['i','j','d','overlap'];P=['i','j','part','field','n','cov','corr','loss']
FIELDS=('gn','gi','b','dv','fee','net','xs')


def merged(frame):
    out=[]
    for r in frame.sort_values('entry').itertuples():
        start=pd.Timestamp(r.entry);end=END if r.exit is None or pd.isna(r.exit) else pd.Timestamp(r.exit)
        if out and start<=out[-1][1]:out[-1]=(out[-1][0],max(end,out[-1][1]))
        else:out.append((start,end))
    return out


def overlaps(trades,dates):
    rows=[];intervals={i:merged(f) for i,f in trades.groupby('i')};dates=pd.DatetimeIndex(dates)
    for i,j in itertools.combinations(range(12),2):
        occupied=set();a=intervals.get(i,[]);b=intervals.get(j,[]);x=y=0
        while x<len(a) and y<len(b):
            left=max(a[x][0],b[y][0]);right=min(a[x][1],b[y][1])
            if left<right:
                end=right.normalize() if right==right.normalize() else right.normalize()+pd.Timedelta(days=1)
                occupied.update(day(d) for d in dates[dates.searchsorted(left.normalize()):dates.searchsorted(end)])
            if a[x][1]<=b[y][1]:x+=1
            else:y+=1
        rows.extend(dict(i=i,j=j,d=d,overlap=1) for d in sorted(occupied))
    return pd.DataFrame(rows,columns=L)


def stats(a,b):
    n=len(a);loss=sum(x<0 and y<0 for x,y in zip(a,b))
    if n<2:return n,None,None,loss
    x=math.fsum(a)/n;y=math.fsum(b)/n;aa=[v-x for v in a];bb=[v-y for v in b]
    cross=math.fsum(u*v for u,v in zip(aa,bb));vx=math.fsum(u*u for u in aa);vy=math.fsum(v*v for v in bb)
    return n,cross/(n-1),None if vx==0 or vy==0 else cross/math.sqrt(vx*vy),loss


def correlations(daily,overlap):
    portfolios={};active={};rows=[]
    for i,f in daily.groupby('i',sort=True):
        portfolios[int(i)]={};active[int(i)]={}
        for d,p in f.groupby('d',sort=True):
            p=p.sort_values('t');portfolios[int(i)][d]={k:math.fsum(float(v) for v in p[k])/17. for k in FIELDS};active[int(i)][d]=bool(p.exp.gt(0).any())
    for i,j in itertools.combinations(range(12),2):
        dates=sorted(portfolios[i]);joint={r.d for r in overlap.loc[(overlap.i==i)&(overlap.j==j)].itertuples()}
        for part in ('R','R1','R2'):
            period=[d for d in dates if part=='R' or ((d<'2019-01-01')==(part=='R1'))]
            for field in (*FIELDS,'common','overlap'):
                chosen=[d for d in period if (field!='common' or active[i][d] and active[j][d]) and (field!='overlap' or d in joint)];key='net' if field in ('common','overlap') else field
                n,cov,corr,loss=stats([portfolios[i][d][key] for d in chosen],[portfolios[j][d][key] for d in chosen]);rows.append(dict(i=i,j=j,part=part,field=field,n=n,cov=cov,corr=corr,loss=loss))
    return pd.DataFrame(rows,columns=P)
