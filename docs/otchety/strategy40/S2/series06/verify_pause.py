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
