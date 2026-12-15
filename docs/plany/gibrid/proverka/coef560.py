"""K563 coefficient certificate from independent histories; no author implementation."""
import numpy as np
import pandas as pd
import krug560 as m


def main():
    assert (m.ROOT/'proverka/ADMISSION_560.csv').exists()
    m.FINAL_APPROVED=True
    raw=m.read_raw('2026-02-03');history=m.pairs(raw)
    reported=pd.read_csv(m.ROOT/'deep_560/COEF.csv',float_precision='round_trip')
    assert pd.to_datetime(reported.cut).between('2015-01-01','2026-01-01').all()
    assert not reported.duplicated(['cut','h','ticker','k','model']).any()
    records=[]
    for cut,source in reported.groupby('cut'):
        fitted=m.fit(history,pd.Timestamp(cut));jobs=fitted[1]
        for row in source.itertuples():
            key=(row.h,row.ticker);job=jobs[key]
            assert row.n==job['n'] and bool(row.active)==job['active']
            if not job['active']:
                records.append(dict(cut=cut,h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=False));continue
            hit=job['positive'];D=job['D'];pos=D[hit];tail=pos[pos>1]-1
            meta=dict(c=job['c'],d=job['d'],q=job['q'],hits=int(hit.sum()),tail=len(tail),
                      largest=tail.max()/tail.sum() if len(tail) else 0.,A=job['A'],M=job['M'],r=job['r'],L=job['L'],
                      H=job['H'],G=job['G'],parent=m.donor_prior(jobs,key))
            for name,value in meta.items():
                np.testing.assert_allclose(value,getattr(row,name),atol=1e-14,rtol=1e-12)
            name={'M':'m','R':'r'}.get(row.model,row.model)
            param,own,_=job['co'][row.k,name]
            columns=list(m.WK[row.k])
            if row.model=='T' and row.k!=63 or row.model in ('P','U') and row.k==22 or row.model=='P' and row.k==5:
                columns += [f'x{row.k}']
            train=job['z'] if row.model=='T' else job['z'].loc[hit]
            X=m.prev.design(train[columns].to_numpy(),param)[0]
            if row.model=='T':y=D-job['d']
            elif row.model=='M':y=np.minimum(pos,1)-job['M']
            elif row.model=='R':y=(pos>1).astype(float)-job['r']
            else:y=pos-job['a0']
            rhs=np.einsum('ij,i->j',X,y)
            if row.model=='P' and row.k==22 and param[0][-1]:rhs[-1]+=22*meta['parent']
            matrix=np.einsum('ij,ik->jk',X,X)+22*np.eye(X.shape[1])
            beta=np.array([getattr(row,f'b{j}') for j in range(X.shape[1])])
            residual=np.max(abs(np.einsum('ij,j->i',matrix,beta)-rhs))
            limit=1e-9*max(1.,np.max(abs(rhs)))
            assert residual<=limit
            np.testing.assert_array_equal(beta[~param[0]],0.)
            records.append(dict(cut=cut,h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=True,
                                residual=residual,limit=limit,beta_difference=np.max(abs(beta-own))))
        print('CERT560',cut,len(records),flush=True)
    q=pd.DataFrame(records);q.to_csv(m.ROOT/'proverka/KKT_560.csv',index=False)
    assert len(q)==len(reported)
    print('PASS coefficient records',len(q),'cuts',reported.cut.nunique(),'maximum residual',q.residual.max(),
          'max beta difference',q.beta_difference.max(),flush=True)


if __name__=='__main__':main()
