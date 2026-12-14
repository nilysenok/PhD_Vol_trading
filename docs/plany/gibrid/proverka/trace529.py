"""Reproduce the difference in B and check optimizer for selected active intervals."""
import krug529 as k
from krug529 import np,pd


def inspect(period,h):
    base=k.previous.source.stream(period,h)
    raw,history=k.final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=k.levels(raw,history,base.assign(h=h),U,period)
    for j,key in enumerate(k.K):
        name=f'H529_P{key}'
        F,B,beta=k.mixture(base,X,ready[:,j],j)
        saved=k.compact519.read(k.DATA/f'krug_529/{name}_{period}_h{h}.parquet')
        diff=np.abs(B-saved.B.to_numpy())
        mismatch=diff>1e-14+1e-12*np.abs(saved.B.to_numpy())
        print(period,h,name,mismatch.sum(),diff.max(),flush=True)
        for i in np.flatnonzero(mismatch)[:3]:
            row=base.iloc[i]
            cutoff=row.date.to_period('Q').start_time
            if cutoff==pd.Timestamp('2017-01-01'):cutoff=pd.Timestamp('2016-01-01')
            if cutoff==pd.Timestamp('2019-01-01') and period=='T2019':cutoff=pd.Timestamp('2018-01-01')
            a,n,b=k.registered_model(period,cutoff)[h]
            x=k.five(raw,k.control.features(raw,base.iloc[[i]][['ticker','date']]))
            f,l,u=k.limits(x,a)
            print(row.ticker,row.date,cutoff,'B',B[i],saved.B.iloc[i],'F',F[i],saved[name].iloc[i],'X',X[i,j],saved[f'x{j+1}'].iloc[i], 'inferred b',saved[f'x{j+1}'].iloc[i]/f[0],'our b',b,'limits',l,u,flush=True)
            z=history.loc[history.tp.lt(cutoff)&history.B.gt(0)&np.isfinite(history.rv)&history.rv.ge(0)&history.h.eq(h)
                   &~(history.ticker.eq('IRAO')&history.tp.eq(k.BAD))]
            f,l,u=k.limits(z,a)
            r=z.rv.to_numpy()/f
            free=(l<b[2])&(u>b[2])
            print('active N',free.sum(),'fsum root',(k.fsum(r[free])+17)/(17+free.sum()),'nearest knot',np.min(abs(np.r_[l,u]-b[2])),flush=True)


if __name__=='__main__':
    k.previous=k.load('krug507')
    k.FINAL_APPROVED=True
    for p in ['full','extended','T2019']:
        for h in k.H:inspect(p,h)
