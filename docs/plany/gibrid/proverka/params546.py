"""Independent K549 KKT from registered primary coefficients and raw training rows."""
import hashlib
import krug546 as m
from krug546 import np,pd
ROOT=m.ROOT


def audit():
    path=ROOT/'precision_546/params.csv'
    assert path.is_file(),'Wait for primary parameter export'
    p=pd.read_csv(path,dtype={'end':str,'cut':str},float_precision='round_trip')
    assert p.loc[p['std'].eq(0),'beta'].eq(0).all()
    assert p.loc[p.n.lt(22),'beta'].eq(0).all()
    key=['end','cut','h','ticker','k','j'];assert not p.duplicated(key).any()
    records=[]
    for end,block in p.groupby('end',sort=True):
        m.EARLY_APPROVED=end<='2018-12-31';m.FINAL_APPROVED=not m.EARLY_APPROVED
        raw=m.read_raw(end);history=m.pairs(raw)
        for cut,params in block.groupby('cut',sort=True):
            cutoff=pd.Timestamp(cut);legacy=m.old.fit(history,cutoff)
            use=history.tp.lt(cutoff)&history.B.gt(0)&np.isfinite(history.rv)&history.rv.ge(0)&history.h.gt(0)&~(history.ticker.eq('IRAO')&history.tp.eq(m.BAD))
            z=history.loc[use];known=np.isfinite(z[m.CW+['Z','persistent','target_O','target_I']]).all(axis=1).to_numpy();z=z.loc[known]
            D=m.old.control_D(z,legacy)
            available={key:ids for key,ids in z.groupby(['h','ticker']).indices.items()}
            for (h,name,k),given in params.groupby(['h','ticker','k'],sort=True):
                j=m.H.index(h);i=m.TICKERS.index(name);ids=available.get((h,name),np.array([],int))
                q=z.iloc[ids];r=q.rv.to_numpy()/D[ids];n=len(q)
                given=given.sort_values('j');dim=3 if k==63 else 5
                np.testing.assert_array_equal(given.j,np.arange(dim));assert given.n.eq(n).all()
                values=q[m.CW].to_numpy()
                if k==63:values=m.transform63(values)
                want=np.zeros((dim,2)) if n<22 else np.array([m.standard(values[:,j]) for j in range(dim)])
                np.testing.assert_allclose(given[['mean','std']],want,rtol=1e-12,atol=1e-14)
                beta=given.beta.to_numpy();assert (abs(beta)<=1).all()
                X=m.matrix(values,given[['mean','std']].to_numpy())
                pg=0. if n<22 else m.projected(X,r,beta)
                reported=given.pg.iloc[0];assert given.pg.eq(reported).all()
                if k!=5:assert pg<=1e-9 and reported<=1e-9,(end,cut,h,name,k,pg,reported)
                records.append(dict(end=end,cut=cut,h=h,ticker=name,k=k,n=n,pg=pg,reported=reported,difference=abs(pg-reported),meanmax=float(abs(given['mean'].to_numpy()-want[:,0]).max()),stdmax=float(abs(given['std'].to_numpy()-want[:,1]).max())))
            print('CHECKED',end,cut,flush=True)
    (ROOT/'proverka/PARAMS_SOURCE_SHA_546.txt').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
    result=pd.DataFrame(records);result.to_csv(ROOT/'proverka/PARAMS_KKT_546.csv',index=False)
    joint=result.k.ne(5)
    print('PASS primary coefficients',len(p),'rows',len(result),'models; joint independent pgmax',result.loc[joint,'pg'].max(),'reported',result.loc[joint,'reported'].max(),'maxpgdisagreement',result.difference.max(),flush=True)


if __name__=='__main__':audit()
