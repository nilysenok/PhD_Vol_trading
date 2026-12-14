"""Numerical reproductions only. No replacement of strict direct-sum decision."""
import krug529 as k
from krug529 import ROOT,np,pd
from rolling529 import rolling

direct=k.five
precise=k.projected
out=[]
errors=[]
estimates={}


def estimate(z,l,u):
    b=precise(z,l,u)
    choices=[b]
    for style in ('quicksort','stable'):
        left=np.argsort(l,kind=style)
        right=np.argsort(u,kind=style)
        il=left[l[left]<b]
        iu=right[u[right]<b]
        lhs=z[il].cumsum()[-1] if len(il) else 0.
        rhs=z[iu].cumsum()[-1] if len(iu) else 0.
        bb=(lhs-rhs+17)/(len(il)-len(iu)+17)
        if np.any((l==b)|(u==b)):bb=b
        choices.append(bb)
    estimates[len(estimates)]=choices
    return b


def all_values(period,method):
    k.five=method
    k.final_history.cache_clear()
    k.projected=estimate
    raw,pairs=k.final_history(period)
    models={}
    for h in k.H:
        base=k.previous.source.stream(period,h)
        q=method(raw,k.control.features(raw,base[['ticker','date']].assign(h=h)))
        U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
        quarters=q.date.dt.to_period('Q')
        values=np.tile(U[:,None],5)
        for periodq in quarters.unique():
            cut=periodq.start_time
            if cut==pd.Timestamp('2017-01-01') or period=='T2019' and cut==pd.Timestamp('2019-01-01'):
                cut=pd.Timestamp(cut.year-1,1,1)
            if cut not in models:
                estimates.clear()
                model=k.fit(pairs,cut)
                models[cut]=model,list(estimates.values())
            model,params=models[cut]
            ix=np.flatnonzero(quarters.eq(periodq)&q.B.notna())
            query=q.iloc[ix]
            values[ix,:3]=k.predict(query,model)[0]
            f,l,u=k.limits(query,model[h][0])
            assert model[h][2][2]==params[k.H.index(h)][0]
            for j in (1,2):
                values[ix,j+2]=f*np.clip(params[k.H.index(h)][j],l,u)
        for j,style in enumerate(['P5','P22','direct','quicksort','stable']):
            name='H529_'+(style if j<2 else 'P63')
            saved=k.compact519.read(k.DATA/f'krug_529/{name}_{period}_h{h}.parquet')
            X=values[:,:3].copy()
            jj=min(2,j)
            X[:,jj]=values[:,j]
            F,B,_=k.mixture(base,X,q.B.notna().to_numpy(),jj)
            row=dict(period=period,h=h,rule=name,B5=method.__name__,style=style,n=len(base))
            for col,actual,ref in [('F',F,saved[name]),('B',B,saved.B),('X',X[:,jj],saved[f'x{jj+1}'])]:
                err=np.abs(actual-ref.to_numpy())
                index=np.flatnonzero(err>1e-14+1e-12*np.abs(ref.to_numpy()))
                row['max_'+col]=err.max()
                row['fail_'+col]=len(index)
                for i in index:
                    errors.append(dict(period=period,h=h,rule=name,B5=method.__name__,style=style,
                                       column=col,ticker=base.ticker.iloc[i],date=base.date.iloc[i],actual=actual[i],reference=ref.iloc[i]))
            out.append(row)
        print(method.__name__,period,h,flush=True)
        pd.DataFrame(out).to_csv(ROOT/'proverka/ALTERNATIVES_529.csv',index=False)
        pd.DataFrame(errors).to_csv(ROOT/'proverka/ERRORS_529.csv',index=False)


if __name__=='__main__':
    k.FINAL_APPROVED=True
    k.previous=k.load('krug507')
    for method in [direct,rolling]:
        for period in ['full','extended','T2019']:all_values(period,method)
    print(pd.DataFrame(out).groupby(['B5','style'])[['max_F','max_X','max_B']].max())
    print(pd.DataFrame(out).groupby(['B5','style'])[['fail_F','fail_X','fail_B']].sum())
