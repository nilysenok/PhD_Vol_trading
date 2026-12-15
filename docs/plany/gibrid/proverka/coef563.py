"""Reconstruct the normal equations from the independent historical panel."""
import argparse
import numpy as np
import pandas as pd
import krug563 as m
from compare563 import read,COEFF,OUT,coef

def system(v):
    R=(v.rv/v.B).to_numpy();D=(v.target_jump/v.B).to_numpy()
    a=np.minimum(1,D);T=np.maximum(0,D-1)
    tm=np.where(v.common563,T,0);ti=np.where(v.personal563,T,0)
    Z,param=m.old.prev.design(v[list(m.COLS)].to_numpy());W,M=Z[:,:6],Z[:,6:]
    for name,y in dict(I=D>0,A=a,Q=D>1,C=R-D,D=D,T=T,R=R,known=tm+ti).items():
        yield name,Z,y-y.mean(),np.ones(len(v))
    for name,X,t in [('market',M,tm),('personal',W,ti),('market_swap',W,tm),('personal_swap',M,ti)]:
        yield name,X,t-t.mean(),np.ones(len(v))
    F=np.divide(D,R,out=np.zeros(len(v)),where=R>0)
    for name,w in [('P22',R),('V22',np.ones(len(v)))]:
        if np.sum(w)>0:
            yield name,Z-np.average(Z,weights=w,axis=0),F-np.average(F,weights=w),w
        else:yield name,Z,F,w

def run(final):
    m.FINAL_APPROVED=final;m.EARLY_APPROVED=not final
    root=m.ROOT
    dest=root/('deep_563' if final else 'early_563')
    report=read(dest/'COEF.csv').set_index(COEFF,verify_integrity=True).sort_index()
    cuts=report.index.get_level_values('cut').unique()
    assert len(cuts)==(45 if final else 13)
    end='2026-02-03' if final else '2018-12-31'
    panel=m.pairs(m.read_raw(end));rows=[]
    for cut in cuts:
        z=m.classify(panel,pd.Timestamp(cut))
        for (h,t),v in z.groupby(['h','ticker']):
            if len(v)<22:continue
            for name,X,tgt,w in system(v):
                r=report.loc[(cut,h,t,name)]
                assert r.n==len(v)
                if not r.active:
                    assert r.c==0
                    continue
                beta=r[[f'b{i}' for i in range(X.shape[1])]].to_numpy(dtype=float)
                assert np.isfinite(beta).all()
                pred=np.einsum('ij,j->i',X,beta)
                g=np.einsum('ij,i->j',X,w*(pred-tgt))+22*beta
                b=np.einsum('ij,i->j',X,w*tgt)
                limit=1e-9*max(1,max(abs(b)))
                err=max(abs(g))
                assert max(err,r.residual)<=limit and r.residual>=0
                rows.append(dict(cut=cut,h=h,ticker=t,model=name,n=r.n,residual=err,limit=limit))
    result=pd.DataFrame(rows)
    assert len(result)==report.active.sum()
    result.to_csv(root/('proverka/KKT_563.csv' if final else 'proverka/early_563/KKT_563.csv'),index=False,mode='x')
    print('KKT',len(rows),'max',result.residual.max(),'worst fraction',(result.residual/result.limit).max())
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--final-approved',action='store_true')
    a=arg.parse_args()
    run(a.final_approved)
    if a.final_approved:coef(m.ROOT/'proverka/COEF_563.csv')
