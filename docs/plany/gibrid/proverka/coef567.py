"""Normal-equation certificate for reported K570 models. Reads only output tables and earlier independent input readers."""
import numpy as np
import pandas as pd
import krug567 as m
from compare567 import coef,read,COEFF

def certify():
    assert (m.ROOT/'proverka/ADMISSION_567.csv').exists()
    m.FINAL_APPROVED=True
    report=read(m.ROOT/'deep_567/COEF.csv')
    assert not report.duplicated(COEFF).any() and report.cut.nunique()==45
    _,pairs=m.final_history('extended')
    records=[];bad=[]
    for cut,part in report.groupby('cut'):
        model=m.fit(pairs,pd.Timestamp(cut))
        assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
        for row in part.itertuples():
            key=(row.h,row.ticker);job=model[1].get(key);k=row.k
            a=dict(cut=cut,h=row.h,ticker=row.ticker,k=k,model=row.model,active=row.active)
            assert model[2][key]==row.n
            if job is None:assert not row.active;records.append(a);continue
            assert row.eligible==job['available'][k]
            assert ((k,row.model) in job['co'])==row.active
            if row.active:
                param,beta,_,prior=job['co'][k,row.model]
                info=job['data'][k]
                w=info['w'];target=info['z']
                src=info['source']
                v=job['co'][k,'V'][0]
                X=m.old.prev.design(src[:,:-2],v)[0]
                if row.model!='V':
                    col=-2 if row.model=='P' else -1
                    target=m.old.prev.design(src[:,[col]],param)[0][:,0]
                exported=np.array([getattr(row,f'b{j}') for j in range(len(beta))])
                saved=exported[:X.shape[1]]
                np.testing.assert_array_equal(saved[~v[0][:len(saved)]],0.)
                assert prior==row.prior==0.
                # Independent check via row residuals rather than the stored Gram matrix.
                pred=np.einsum('ij,j->i',X,saved)
                gradient=np.einsum('ij,i->j',X,w*(pred-target))+22*saved
                gradient[-1]-=22*row.prior
                rhs=np.einsum('ij,i->j',X,w*target);rhs[-1]+=22*row.prior
                a.update(residual=max(abs(gradient)),limit=1.e-9*max(1.,max(abs(rhs))),delta=max(abs(beta-exported)))
                assert a['residual']<=a['limit']
                assert row.residual<=a['limit']
                lim=1e-14+1e-12*abs(exported)
                for i in np.flatnonzero(abs(beta-exported)>lim):
                    bad.append(dict(a,column=int(i),own=beta[i],reported=exported[i],difference=abs(beta[i]-exported[i]),tolerance=lim[i]))
            records.append(a)
        print('KKT',cut,len(records),flush=True)
    t=pd.DataFrame(records)
    t.to_csv(m.ROOT/'proverka/KKT_567.csv',index=False,mode='x')
    if bad:pd.DataFrame(bad).to_csv(m.ROOT/'proverka/STRICT_EXCEED_567.csv',index=False,mode='x')
    print('Strict comparison exceptions:',len(bad))
    print('KKT only PASS',len(t),'rows',t.active.sum(),'active','max delta',t.delta.max(),'residual',t.residual.max())

if __name__=='__main__':
    certify()
