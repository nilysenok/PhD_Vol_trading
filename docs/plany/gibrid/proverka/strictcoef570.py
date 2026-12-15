"""K573 first-order checks on exported coefficients using independently reconstructed inputs."""
import argparse
import numpy as np
import pandas as pd
import strict570
m=strict570.m
m.slope=strict570.slope
from compare570 import read,COEFF

def inspect(c,k,name,row):
    beta=c['beta'];r=c['r']
    vals=np.array([getattr(row,'b'+str(i)) for i in range(17)])
    b=vals[:len(beta)]
    assert np.isfinite(b).all() and np.isnan(vals[len(beta):]).all()
    assert abs(c['prior']-row.prior)<=1.e-14+1.e-12*abs(row.prior)
    d=dict(delta=np.max(abs(b-beta),initial=0.),rank=len(c.get('V',())),live=c['live'],prior=row.prior)
    if k==5:
        X=c['Z'];U,s,V=m.basis(X)
        g=m.ax(X,b);norm=np.linalg.norm(r)
        # Compare minimum-norm representation against the row-space projection.
        rem=b-m.ax(V.T,m.ax(V,b))
        assert np.linalg.norm(rem)<=1.e-10*max(1.,np.linalg.norm(b))
        residual=max(abs(m.ax(U.T,1-r*np.exp(-g)+22*g/len(r))),default=0.)
        limit=1.e-9*max(1.,norm)
        assert row.prior==0.
    elif k==22 and name=='V':
        assert row.prior==row.residual==0 and not len(b)
        residual=limit=0.
    else:
        W=c['Z'];x=c['x'];q=x-m.ax(W,b[:-1])
        assert abs(b[-1])<=1
        assert np.linalg.norm(m.ax(W.T,q))<=1.e-9*max(1.,np.linalg.norm(x)*np.linalg.norm(W))
        if not c['live']:assert b[-1]==0.;residual=0.
        else:
            d['slope']=b[-1]
            v=r*np.exp(-b[-1]*q)
            derivative=((1-v)*q).sum()+22*(b[-1]-row.prior)
            second=(q*q*v).sum()+22
            residual=abs(b[-1]-np.clip(b[-1]-derivative/second,-1,1))
        if k==22 or name=='V':assert row.prior==0.
        limit=1.e-10
    assert 0<=row.residual<=limit and residual<=limit
    d.update(residual=residual,limit=limit)
    return d

def certify(final):
    assert (m.ROOT/'proverka/ADMISSION_570.csv').exists()
    m.EARLY_APPROVED=not final;m.FINAL_APPROVED=final
    folder='deep_570' if final else 'early_570'
    report=read(m.ROOT/folder/'COEF.csv')
    assert not report.duplicated(COEFF).any() and report.cut.nunique()==(45 if final else 13)
    p=m.final_history('extended')[1] if final else m.pairs(m.read_raw('2018-12-31'))
    records=[]
    for cut,part in report.groupby('cut'):
        model=m.fit(p,pd.Timestamp(cut))
        assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
        for row in part.itertuples():
            key=(row.h,row.ticker);job=model[1].get(key);k=row.k
            a=dict(cut=cut,h=row.h,ticker=row.ticker,k=k,model=row.model,active=row.active)
            assert model[2][key]==row.n
            if job is None:assert not row.active;records.append(a);continue
            assert row.eligible==job['available'][k]
            assert ((k,row.model) in job['co'])==row.active
            if row.active:a.update(inspect(job['co'][k,row.model],k,row.model,row))
            records.append(a)
        print('first-order',cut,len(records),flush=True)
    t=pd.DataFrame(records)
    err=0.
    for key,v in t[t.active&(t.k==63)&(t.model!='V')].groupby(['cut','h','model']):
        theta=v.slope.sum()/(1+v.live.sum())
        err=max(err,max(abs(v.prior-theta)))
    assert err<=1.e-11
    t.to_csv(m.ROOT/'proverka'/('KKT_STRICT_570.csv' if final else 'KKT_EARLY_570.csv'),index=False,mode='x')
    print('KKT PASS',len(t),'rows',t.active.sum(),'active','max delta',t.delta.max(),'theta max',err)
    print(t.groupby(['k','model']).agg({'rank':'min','live':'sum','residual':'max'}))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--final-approved',action='store_true')
    certify(parser.parse_args().final_approved)
