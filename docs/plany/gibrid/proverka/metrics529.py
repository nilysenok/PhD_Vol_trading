"""Audit controls and metrics with direct solution, collecting ALL B violations."""
import krug529 as k
from krug529 import ROOT,DATA,np,pd,compact519,K
from functools import lru_cache

violations=[]
records=[]


@lru_cache(None)
def checked(period,h,n=529):
    assert n==529
    base=k.previous.source.stream(period,h)
    raw,history=k.final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=k.levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,key in enumerate(K):
        rule=f'P{key}'
        name=f'H529_{rule}'
        p=base.copy()
        F,B,beta=k.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X
        p[['b1','b2','b3']]=beta
        p['B']=B
        p[name]=F
        saved=compact519.read(DATA/f'krug_529/{name}_{period}_h{h}.parquet')
        bad=~np.isclose(B,saved.B.to_numpy(),rtol=1e-12,atol=1e-14)
        for i in np.flatnonzero(bad):
            violations.append(dict(period=period,h=h,rule=name,ticker=p.ticker.iloc[i],date=p.date.iloc[i],B=B[i],reference=saved.B.iloc[i]))
        np.testing.assert_array_equal(F[~ready[:,j]],base[k.previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        records.append(dict(period=period,h=h,k=key,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max()),B_errors=int(bad.sum())))
        out[rule]=p
    return out


if __name__=='__main__':
    k.FINAL_APPROVED=True
    k.previous=k.load('krug507')
    rules=('P5','P22','P63')
    m=k.previous.metrics
    m.old.RULES[529]=rules
    print('B evaluated separately below on all rows, with original tolerances',flush=True)
    m.audit(529,predict=checked,rules=rules,extra_columns=(k.previous.BASE,'x1','x2','x3','b1','b2','b3'))
    k.previous.core.binding.RULES[529]=rules
    k.previous.core.binding.retained_baseline(529)
    m.old.rmse_comparison(529)
    for rule in rules:m.old.benchmark_tables(529,rule)
    rows=[]
    for h in k.H:
        p=checked('T2019',h,529)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index()
    other=pd.read_csv(ROOT/'deep_529/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index)
    np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    print('PASS CHANNELS',flush=True)
    assert len(records)==27 and sum(x['n'] for x in records)==752043
    pd.DataFrame(records).to_csv(ROOT/'proverka/NUMERICS_529.csv',index=False)
    pd.DataFrame(k.INPUTS).to_csv(ROOT/'proverka/INPUTS_529.csv',index=False)
    print('B absolute max',max(x['max_dB'] for x in records),'F absolute max',max(x['max_dforecast'] for x in records),flush=True)
    print(pd.DataFrame(violations).to_string(index=False),flush=True)
    assert not violations, 'STRICT FAIL B'
