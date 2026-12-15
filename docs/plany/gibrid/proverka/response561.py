"""Numerical diagnosis of three registered early sums on fixed own X; no new model selection."""
import numpy as np
import pandas as pd
import krug561 as m
from precision561 import exact_sum

def main():
    m.NORMAL_ORDER=True;p=pd.read_pickle(m.ROOT/'proverka/HISTORY_561_full.pkl');cut=pd.Timestamp('2018-01-01');model=m.fit(p,cut)
    reported=pd.read_csv(m.ROOT/'early_561/COEF.csv',float_precision='round_trip').set_index(['cut','h','ticker','k','model'])
    diagnostics=pd.read_csv(m.ROOT/'early_561/diagnostics.csv',float_precision='round_trip').set_index(['branch','h','ticker','k'])
    rows=[]
    for h,t,k,side in [(5,'SBER',5,'down'),(5,'MTSS',63,'down'),(22,'MTSS',63,'up')]:
        query=p[p.h.eq(h)&p.ticker.eq(t)&p.date.between(cut,'2018-12-31')&p.tp.between(cut,'2018-12-31')&p.B.gt(0)&p.rv.ge(0)]
        job=model[1][h,t];full=list(m.WK[k])+[f'x{k}'];z=job['z'];z=z[np.isfinite(z[full]).all(1)];co=dict(job['co']);j=list(m.K).index(k)
        variants={'direct':(z.rv/z.B).to_numpy()-(job['c']+job['d']),
                  'split_R':((z.rv-z.target_jump)/z.B+z.target_jump/z.B).to_numpy()-(job['c']+job['d']),
                  'subtract_separately':(z.rv/z.B).to_numpy()-job['c']-job['d']}
        for variant in list(variants)+['frozen_beta_control']:
            diff=0.;residual=0.
            for name in ['P','V']:
                par,oldbeta,err=co[k,name];columns=list(m.WK[k]) if name=='V' else full
                Z=m.old.prev.design(z[columns].to_numpy(),par)[0];matrix=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1])
                exported=reported.loc[('2018-01-01',h,t,k,name)];b0=np.array([exported[f'b{v}'] for v in range(Z.shape[1])])
                rhs=np.einsum('ij,i->j',Z,variants.get(variant,variants['direct']));beta=b0 if variant=='frozen_beta_control' else np.linalg.solve(matrix,rhs)
                beta[~par[0]]=0;diff=max(diff,np.max(abs(beta-b0)));residual=max(residual,np.max(abs(matrix@beta-rhs)))
                job['co'][k,name]=(par,beta,err)
            out=m.predict(query,model);P,V=out[0][:,j],out[4][:,j];rv=query.rv.to_numpy();mask=(P<V if side=='down' else P>V)&(rv>0)
            raw=m.fsum(m.loss(rv[mask],P[mask])-m.loss(rv[mask],V[mask]));exact=exact_sum(rv,P,V,mask);ref=diagnostics.loc[('T2019',h,t,k),side];limit=1e-14+1e-12*abs(ref)
            rows.append(dict(h=h,ticker=t,k=k,side=side,variant=variant,n=int(mask.sum()),reported=ref,raw=raw,decimal=exact,raw_delta=raw-ref,decimal_delta=exact-ref,arithmetic=raw-exact,beta_difference=diff,residual=residual,limit=limit,exceeds=abs(exact-ref)>limit))
        job['co']=co
    q=pd.DataFrame(rows);q.to_csv(m.ROOT/'proverka/RESPONSE_561.csv',index=False);print(q.to_string(index=False),flush=True)
if __name__=='__main__':main()
