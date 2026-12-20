import numpy as np

LIVE = "ABCDEFGIJ"


def choices(c):
    moves=np.rint(np.log(c[1:]/c[:-1])*1.e12).astype(np.int64)
    senior,middle,last=np.split(moves,[189,231])
    y=moves.sum()
    q,m=y-senior.sum(),last.sum()
    nested=min(y,q,m)>0
    pair=min(y,m)>0
    jump=c[-1].round(12)>c[-22:-1].round(12).max()
    speed=0<y<12*m
    erased=all(seg.sum()<=seg.max() for seg in (senior,middle,last))
    flags=dict(A=nested and senior.sum()<=0,B=jump and senior.sum()>0 and middle.sum()<=0,
               C=speed and erased,D=nested,E=jump and y>0 and q<=0,
               F=nested and speed,G=pair,I=jump and pair,J=speed)
    return {k for k,value in flags.items() if value}


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    if i>=253:
        for j in np.flatnonzero(team&~held[-1]):
            z=d['c'][i-253:i,j]
            if d['fresh'][i-253:i,j].all() and np.isfinite(z).all() and min(z)>0:
                if key in choices(z):
                    trace[j]=1
                    team[j]=False
    return team
