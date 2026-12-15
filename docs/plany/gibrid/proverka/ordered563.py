"""K566. Audit the owner's stated float64 order, apart from the first calculation."""
import inspect
import numpy as np
import pandas as pd
import krug563 as m
from compare563 import ROOT,read,COEFF,OUT

def peers(s):
    tab=s.pivot(index='date',columns='ticker',values='rv').sort_index(axis=1)
    names=list(tab.columns)
    assert names==sorted(names) and len(names)==17
    y=tab.to_numpy(copy=True);b=np.full_like(y,np.nan)
    f=s.pivot(index='date',columns='ticker',values='jump').reindex_like(tab).to_numpy()
    for col,name in enumerate(names):
        rows=np.flatnonzero(~np.isnan(y[:,col]))
        if name=='IRAO':y[tab.index==m.BAD,col]=np.nan
        w=np.lib.stride_tricks.sliding_window_view(y[rows[:-1],col],22)
        ok=(w>0).all(1)&np.isfinite(w).all(1)
        b[rows[22:][ok],col]=w[ok].mean(1)
    alive=(y>0)&(b>0)
    safe=np.where(alive,y,1.)
    ratio=np.log(safe/np.where(alive,b,1.))
    matrices=[np.log(safe),ratio,(f>0).astype(float),np.where(alive,f/safe,0.)]
    out={}
    for i,name in enumerate(names):
        remaining=np.arange(17)!=i
        valid=alive[:,remaining]
        n=valid.sum(1)
        def avg(x):return np.where(valid,x,0.).sum(1)/np.maximum(1,n)
        a,c,j,g=[avg(x[:,remaining]) for x in matrices]
        std=np.sqrt(avg((ratio[:,remaining]-c[:,None])**2))
        value=np.column_stack([n/16,a,c,std,j,g]);value[n<2,1:]=0.
        out[name]=pd.DataFrame(value,index=tab.index,columns=m.M).loc[s.loc[s.ticker==name,'date']]
    return out

def ridge(X,y,w=None):
    if w is None:
        w=np.ones(len(X));v=y-y.mean()
    else:
        if w.sum()==0:return np.zeros(X.shape[1]),0.
        X=X-np.average(X,axis=0,weights=w)
        v=y-np.average(y,weights=w)
    lhs=np.einsum('ij,ik->jk',X,X*w[:,None])+22*np.eye(X.shape[1])
    rhs=np.einsum('ij,i->j',X,w*v)
    sol=np.linalg.solve(lhs,rhs)
    err=np.max(abs(np.einsum('ij,j->i',lhs,sol)-rhs))
    assert np.isfinite(sol).all() and err<=1e-9*max(1.,np.max(abs(rhs)))
    return sol,err

def main():
    m.FINAL_APPROVED=True
    m.peers=peers
    m.ridge=ridge
    # Reuse the independently written model with the stated arithmetic for C.
    exec(inspect.getsource(m.train).replace('C=R-D','C=(y-v.target_jump.to_numpy())/B'),vars(m))
    panel=m.final_history('extended')[1]
    cuts=sorted(set(read(ROOT/'proverka/COEF_563.csv').cut)|set(read(OUT/'coef.csv').cut))
    assert len(cuts)==45
    for cut in cuts:
        z=m.classify(panel,pd.Timestamp(cut))
        for (h,t),v in z.groupby(['h','ticker']):
            job=m.train(v);meta=job['meta']
            for name,(vec,error) in job['co'].items():
                row=dict(cut=cut,h=h,ticker=t,n=meta['n'],c=meta['c'],d=meta['d'],b=job['b'],model=name,active=True,residual=error)
                row.update({f'b{i}':x for i,x in enumerate(vec)})
                m.COEF.append(row)
    file=ROOT/'proverka/COEF_ORDERED_563.csv'
    pd.DataFrame(m.COEF).to_csv(file,index=False,mode='x')
    a=read(file).set_index(COEFF,verify_integrity=True).sort_index()
    b=read(ROOT/'deep_563/COEF.csv').set_index(COEFF,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a.n,b.n)
    cols=['c','d','b']+[f'b{i}' for i in range(12)]
    diff=(a[cols]-b[cols]).abs()
    np.testing.assert_array_equal(a[cols].isna(),b[cols].isna())
    excess=diff>(1e-14+1e-12*b[cols].abs())
    print('K566 ordered',len(a),len(cuts),'max',diff.max().max(),'excess',int(excess.sum().sum()))
    if excess.any().any():
        print(diff[excess].stack().to_string())
        raise AssertionError('component tolerance')

if __name__=='__main__':main()
