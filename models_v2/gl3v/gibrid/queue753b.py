"""K756B: high precision terminal-date probabilities and residuals."""
from decimal import Decimal as D
from mpmath import mp
import numpy as np
from . import queue744 as c,queue753 as f

ZERO=D(0)
ONE=D(1)


def terminal(p,month,horizons):
    """For day t the previous session is either s or the last success."""
    size=max(horizons)
    hist=[[ONE]+[ZERO]*(size-1)]
    new_month=[ZERO]*size
    law={h:[] for h in horizons}
    for t,prob in enumerate(p,1):
        a=hist[-1]
        if month[t]!=month[t-1]:
            new_month=a
        for h in horizons:
            k=h-1
            gap=hist[t-3][k]*(ONE-p[t-3])*(ONE-p[t-2])*prob if t>=3 else ZERO
            law[h].append((a[k]*prob,gap,new_month[k]*prob))
        miss=ONE-prob
        new_month=[v*miss for v in new_month]
        hist.append([a[0]*miss]+[a[j]*miss+a[j-1]*prob for j in range(1,size)])
    return {h:(law[h],sum(hist[-1][:h])) for h in horizons}


def profile(dt,wd,mo,fri,tags,cells,law,h):
    paths,tail=law
    vector=[ZERO]*25
    fixed=np.flatnonzero(cells<5)+1
    t=int(fixed[h-1])
    q=0 if h==1 else int(fixed[h-2])
    overlap=ZERO
    for j,(prob,gap,turn) in enumerate(paths,1):
        if j==t:
            prob+=tail
            if t-q>=3:
                gap+=tail
            if mo[t]!=mo[q]:
                turn+=tail
        vector[wd[j]]+=prob
        vector[7+mo[j]%12]+=prob
        vector[19]+=gap
        vector[20]+=turn
        if fri[j]:
            vector[21]+=prob
        for k,hit in enumerate(tags[j-1]):
            if hit:
                vector[22+k]+=prob
        if tags[j-1].sum()>1:
            overlap+=prob
    assert abs(sum(vector[:7])-ONE)<D('1e-45')
    return vector,tail,overlap


def rows(s,old,cut):
    union=np.unique(np.concatenate(old))
    if union[-1]>=cut:
        raise ValueError('calendar')
    count=sum(map(len,old))
    keys=sorted(set(map(len,old)))
    n=len(union)
    alpha={v:(D(v)+22*D(count)/(17*n))/(n+22) for v in keys}
    hist=np.bincount(c.cell(np.arange(union.min(),cut)),minlength=14)
    hit=np.bincount(c.cell(union),minlength=14)
    grid=s[:,None]+np.arange(67)
    cells=c.cell(grid[:,1:])
    tags=f.flags(grid[:,1:])
    wd=c.weekday(grid).tolist()
    mo=c.month(grid).astype(int).tolist()
    fri=((c.weekday(grid)==4)&(c.day(grid)<=7)).tolist()
    result={h:{} for h in c.H}
    for v in keys:
        freq=[alpha[v]*int(2*k+1)/int(2*t+2) for k,t in zip(hit,hist)]
        for h in c.H:
            result[h][v]=[]
        for j,t in enumerate(s):
            law=terminal([freq[k] for k in cells[j]],mo[j],c.H)
            for h in c.H:
                result[h][v].append(profile(t,wd[j],mo[j],fri[j],tags[j],cells[j],law[h],h))
    return tags,result


def eigen(G):
    values,U=mp.eigsy(G)
    high=mp.norm(G,mp.inf)
    residual=G*U-U*mp.diag(values)
    defect=mp.norm(residual,mp.inf)/high
    assert defect<mp.mpf('1e-30')
    return values,U,defect


def projection(G,groups,n):
    """Within-group name contrasts have eigenvalue n and zero target loading."""
    extra=17-groups
    def select(mat):
        vals,U,defect=eigen(mat)
        upper=max(vals[len(vals)-1],n if extra else 0)
        live=[j for j,x in enumerate(vals) if x>upper*mp.mpf('1e-18')]
        rank=len(live)+(extra if n>upper*mp.mpf('1e-18') else 0)
        return rank,live,vals,U,defect
    rank,_,_,_,defect=select(G)
    for k in range(G.rows-3,G.rows):
        ids=[j for j in range(G.rows) if j!=k]
        reduced=mp.matrix([[G[i,j] for j in ids] for i in ids])
        cross=mp.matrix([G[i,k] for i in ids])
        sub,live,vals,U,err=select(reduced)
        a=U.T*cross
        rem=G[k,k]-mp.fsum(a[j]**2/vals[j] for j in live)
        rms=mp.sqrt(rem/(n*17)) if rank!=sub else mp.mpf('0')
        assert rank==sub or (rank==sub+1 and rem>0)
        yield rank,sub,float(rms),float(max(defect,err))


def geometry(old,items):
    size=len(items)
    n=len(next(iter(items.values())))
    G=mp.matrix(size+25)
    for j,(v,records) in enumerate(items.items()):
        group=sum(len(x)==v for x in old)
        G[j,j]=n
        cols=list(zip(*(a[0] for a in records)))
        for k,col in enumerate(cols):
            G[j,k+size]=G[k+size,j]=mp.sqrt(group)*mp.mpf(str(sum(col)))
            for l in range(k+1):
                value=sum(x*y for x,y in zip(col,cols[l]))*group
                G[k+size,l+size]+=mp.mpf(str(value))
                G[l+size,k+size]=G[k+size,l+size]
    yield from projection(G,size,n)


def design(days,s,cut):
    old=[a[a<cut] for a in days]
    tags,profiles=rows(s,old,cut)
    for h,items in profiles.items():
        data=[items[len(a)] for a in old]
        mass=np.array([[row[0][-3:] for row in block] for block in data],dtype=object).transpose(1,0,2)
        tail=max(row[1] for block in data for row in block)
        overlap=sum(row[2]>D('1e-12') for block in data for row in block)
        yield h,tags,mass,list(geometry(old,items)),float(tail),overlap
