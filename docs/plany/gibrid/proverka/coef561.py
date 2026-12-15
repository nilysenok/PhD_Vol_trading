"""K564 independent normal-equation certificate; no forecasts replay author betas."""
import numpy as np
import pandas as pd
import krug561 as m

def main():
    assert (m.ROOT/'proverka/ADMISSION_561.csv').exists()
    m.NORMAL_ORDER=True
    history=pd.read_pickle(m.ROOT/'proverka/HISTORY_561_extended.pkl')
    reported=pd.read_csv(m.ROOT/'deep_561/COEF.csv',float_precision='round_trip')
    assert pd.to_datetime(reported.cut).between('2015-01-01','2026-01-01').all()
    keys=['cut','h','ticker','k','model'];assert not reported.duplicated(keys).any();records=[]
    for cut,source in reported.groupby('cut'):
        fitted=m.fit(history,pd.Timestamp(cut));jobs=fitted[1]
        for row in source.itertuples():
            job=jobs[(row.h,row.ticker)];k=row.k;name=row.model
            assert row.n==job['n'];np.testing.assert_allclose([row.c,row.d],[job['c'],job['d']],rtol=1e-12,atol=1e-14)
            assert row.eligible==job['available'][k]
            live=(k,name) in job['co'];assert bool(row.active)==live
            if not live:records.append(dict(cut=cut,h=row.h,ticker=row.ticker,k=k,model=name,active=False));continue
            full=list(m.WK[k])+[f'x{k}'];z=job['z'];z=z[np.isfinite(z[full]).all(1)]
            columns=list(m.WK[k]) if name=='V' else full
            param,own,_=job['co'][k,name];Z=m.old.prev.design(z[columns].to_numpy(),param)[0]
            y=(z.target_jump/z.B-job['d']).to_numpy() if name=='T' else (z.rv/z.B-job['c']-job['d']).to_numpy()
            rhs=np.einsum('ij,i->j',Z,y);matrix=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1]);beta=np.array([getattr(row,f'b{j}') for j in range(Z.shape[1])])
            residual=np.max(abs(np.einsum('ij,j->i',matrix,beta)-rhs));limit=1e-9*max(1.,np.max(abs(rhs)))
            assert residual<=limit;np.testing.assert_array_equal(beta[~param[0]],0.)
            np.testing.assert_allclose(own,beta,rtol=1e-12,atol=1e-14)
            records.append(dict(cut=cut,h=row.h,ticker=row.ticker,k=k,model=name,active=True,residual=residual,limit=limit,beta_difference=np.max(abs(beta-own))))
        print('CERT561',cut,len(records),flush=True)
    q=pd.DataFrame(records);q.to_csv(m.ROOT/'proverka/KKT_561.csv',index=False)
    assert len(q)==len(reported);print('PASS coefficient records',len(q),'cuts',reported.cut.nunique(),'maximum residual',q.residual.max(),'max beta difference',q.beta_difference.max(),flush=True)
if __name__=='__main__':main()
