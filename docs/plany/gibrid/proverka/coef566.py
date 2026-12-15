"""Normal-equation certificate for reported K569 models. Reads only output tables and earlier independent input readers."""
import numpy as np
import pandas as pd
import krug566 as m
from compare566 import coef,read,COEFF

def certify():
    assert (m.ROOT/'proverka/ADMISSION_566.csv').exists()
    m.FINAL_APPROVED=True
    report=read(m.ROOT/'deep_566/COEF.csv')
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
                cols=list(range(info['source'].shape[1]-2))
                if row.model!='V':cols.append(-2 if row.model=='P' else -1)
                X=m.old.prev.design(info['source'][:,cols],param)[0]
                saved=np.array([getattr(row,f'b{j}') for j in range(len(beta))])
                np.testing.assert_array_equal(saved[~param[0][:len(beta)]],0.)
                np.testing.assert_allclose(row.prior,prior,rtol=1e-12,atol=1e-14)
                # Independent check via row residuals rather than the stored Gram matrix.
                pred=np.einsum('ij,j->i',X,saved)
                gradient=np.einsum('ij,i->j',X,w*(pred-target))+22*saved
                gradient[-1]-=22*row.prior
                rhs=np.einsum('ij,i->j',X,w*target);rhs[-1]+=22*row.prior
                a.update(residual=max(abs(gradient)),limit=1.e-9*max(1.,max(abs(rhs))),delta=max(abs(beta-saved)))
                assert a['residual']<=a['limit']
                assert row.residual<=a['limit']
                lim=1e-14+1e-12*abs(saved)
                for i in np.flatnonzero(abs(beta-saved)>lim):
                    bad.append(dict(a,column=int(i),own=beta[i],reported=saved[i],difference=abs(beta[i]-saved[i]),tolerance=lim[i]))
            records.append(a)
        print('KKT',cut,len(records),flush=True)
    t=pd.DataFrame(records)
    t.to_csv(m.ROOT/'proverka/KKT_566.csv',index=False,mode='x')
    if bad:pd.DataFrame(bad).to_csv(m.ROOT/'proverka/STRICT_EXCEED_566.csv',index=False,mode='x')
    print('Strict comparison exceptions:',len(bad))
    print('KKT only PASS',len(t),'rows',t.active.sum(),'active','max delta',t.delta.max(),'residual',t.residual.max())

if __name__=='__main__':
    certify()
