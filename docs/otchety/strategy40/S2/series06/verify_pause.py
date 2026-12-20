"""Reconstruct choices and timestamps from completed prices only."""
import numpy as np
from series05.verify_loss import hits
from series05.verify import confirm


def check(p,sig,k,x,s,due):
    confirm(p,sig,k,x,s,due>0,deadline=np.where(due[p.first:]>0,due[p.first:],224))


def verify258(p,sig):
    x,s,e=hits(p)
    g=p.close[:,:,0]
    f=p.close[:,:,1]
    for k in 'ABCDT':
        due=e.astype(int)*224
        if k!='D':
            for i,j in zip(*np.where(e)):
                if not p.close[i,j,45]>=g[i,j]:
                    continue
                due[i,j]=62
                if k=='T':
                    continue
                ok=(f<g if k=='A' else f>=g) if k!='B' else None
                if ok is None or ok[i+2,j]:
                    due[i+2,j]=116
                elif ok[i+3,j]:
                    due[i+3,j]=62
        check(p,sig,k,x,s,due)
    return dict.fromkeys('ABCDT',2)


def verify259(p,sig):
    x,s,e=hits(p)
    entries={}
    for k in 'ABCDT':
        due=np.zeros_like(e,int)
        slot=np.full_like(due,2)
        for i,j in zip(*np.where(e)):
            g=p.close[i,j,0]
            cut=p.close[i,j,7 if k=='C' else 45]
            if k=='D' or (k=='C' and cut<g):
                due[i,j]=224
                if k=='C':
                    slot[i,j]=8
            elif k=='T' or (k=='B' and cut>=g):
                due[i+2,j]=116
            elif k in 'AC' and cut>=g:
                f=p.close[i+2:i+4,j,:2]
                if f[0,0]>f[0,1]:
                    due[i+2,j]=116
                elif f[1,0]>f[1,1]:
                    due[i+3,j]=62
        check(p,sig,k,x,s,due)
        entries[k]=slot[p.first:]
    return entries
