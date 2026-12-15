"""Registered K564 early sums: separate beta error from loss arithmetic. No new scores."""
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import krug561 as m
R=m.ROOT

def exact_sum(rv,P,V,mask):
    with localcontext() as c:
        c.prec=80;value=Decimal(0)
        for r,p,v in zip(rv[mask],P[mask],V[mask]):
            r,p,v=map(Decimal.from_float,map(float,(r,p,v)))
            value+=r/p-r/v+(p/v).ln()
        return float(value)

def main():
    assert (R/'proverka/ADMISSION_561.csv').exists()
    history=pd.read_pickle(R/'proverka/HISTORY_561_full.pkl')
    reported=pd.read_csv(R/'early_561/COEF.csv',float_precision='round_trip').set_index(['cut','h','ticker','k','model'])
    published=pd.read_csv(R/'early_561/diagnostics.csv',float_precision='round_trip').set_index(['branch','h','ticker','k'])
    records=[];cert=[]
    for branch,year in [('full',2016),('T2019',2018)]:
        start=pd.Timestamp(f'{year}-01-01');end=pd.Timestamp(f'{year}-12-31');model=m.fit(history,start)
        query=history[history.date.between(start,end)&history.tp.between(start,end)&history.B.gt(0)&history.rv.ge(0)&history.h.gt(0)]
        original=m.predict(query,model)
        for (h,t),job in model[1].items():
            for (k,name),(param,beta,err) in list(job['co'].items()):
                row=reported.loc[(str(start.date()),h,t,k,name)];b=np.array([row[f'b{j}'] for j in range(len(beta))])
                full=list(m.WK[k])+[f'x{k}'];z=job['z'];z=z[np.isfinite(z[full]).all(1)];columns=list(m.WK[k]) if name=='V' else full
                Z=m.old.prev.design(z[columns].to_numpy(),param)[0];y=(z.target_jump/z.B-job['d']).to_numpy() if name=='T' else (z.rv/z.B-job['c']-job['d']).to_numpy()
                rhs=np.einsum('ij,i->j',Z,y);M=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1]);res=np.max(abs(M@b-rhs));lim=1e-9*max(1.,np.max(abs(rhs)))
                assert res<=lim;cert.append(dict(branch=branch,h=h,ticker=t,k=k,model=name,residual=res,limit=lim))
                job['co'][k,name]=(param,b,err)
        frozen=m.predict(query,model)
        for (h,t),ix in query.groupby(['h','ticker']).indices.items():
            rv=query.rv.to_numpy()[ix];positive=rv>0
            for j,k in enumerate(m.K):
                p,v=original[0][ix,j],original[4][ix,j];pf,vf=frozen[0][ix,j],frozen[4][ix,j]
                for name,side in [('down',p<v),('up',p>v)]:
                    side=side&positive;fs=(pf<vf if name=='down' else pf>vf)&positive
                    raw=m.fsum(m.loss(rv[side],p[side])-m.loss(rv[side],v[side]));high=exact_sum(rv,p,v,side);same_beta=exact_sum(rv,pf,vf,fs);old=float(published.loc[(branch,h,t,k),name]);limit=1e-14+1e-12*abs(old)
                    records.append(dict(branch=branch,h=h,ticker=t,k=k,side=name,reported=old,own=raw,own_decimal=high,frozen_beta_decimal=same_beta,arithmetic=raw-high,beta_effect=high-same_beta,delta=raw-old,limit=limit,exceeds=abs(raw-old)>limit,same_beta_delta=same_beta-old,same_beta_exceeds=abs(same_beta-old)>limit,mask_changes=int(np.count_nonzero(side!=fs))))
        print('PRECISION561',branch,flush=True)
    q=pd.DataFrame(records);q.to_csv(R/'proverka/PRECISION_SUMS_561.csv',index=False);pd.DataFrame(cert).to_csv(R/'proverka/EARLY_KKT_561.csv',index=False)
    print('Registered sums',len(q),'original exceeds',q.exceeds.sum(),'fixed beta still exceeds',q.same_beta_exceeds.sum(),'max arithmetic',q.arithmetic.abs().max(),'max beta effect',q.beta_effect.abs().max(),'max fixed beta delta',q.same_beta_delta.abs().max(),flush=True)
if __name__=='__main__':main()
