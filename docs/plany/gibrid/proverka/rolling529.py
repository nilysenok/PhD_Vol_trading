"""Uniform alternative five-return summation, same samples and tolerance."""
import krug529 as k
from krug529 import np,pd,ROOT,TICKERS
import trace529
direct=k.five
rows=[]


def rolling(raw,q):
    check=direct(raw,q)
    rolled=np.full(len(q),np.nan)
    for name,i in q.groupby('ticker').indices.items():
        d=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=d.date.searchsorted(q.date.iloc[i],side='left')
        keep=q.B.iloc[i].notna().to_numpy()
        v=d.rv.rolling(5,min_periods=5).mean()
        assert (stop[keep]>=5).all()
        rolled[i[keep]]=v.to_numpy()[stop[keep]-1]
    assert np.array_equal(np.isfinite(rolled),check.B5.notna())
    return q.assign(B5=rolled)


def differences():
    for end in ('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03'):
        k.FINAL_APPROVED=end>'2018-12-31'
        k.EARLY_APPROVED=not k.FINAL_APPROVED
        x=k.read_raw(end)
        q=k.control.features(x,x[['ticker','date']])
        u=direct(x,q)
        d=rolling(x,q)
        keep=u.B.notna()
        err=(d.B5-u.B5).abs()
        for year in sorted(q.date.dt.year.unique()):
            y=(q.date.dt.year==year)&keep
            if not y.any():continue
            worst=err[y].idxmax()
            rows.append(dict(end=end,year=year,n=y.sum(),differences=(err[y]>0).sum(),max_abs=err[worst],
                             max_rel=(err[y]/u.B5[y]).max(),ticker=d.ticker[worst],date=d.date[worst],
                             direct=u.B5[worst],rolled=d.B5[worst]))
    pd.DataFrame(rows).to_csv(ROOT/'proverka/ROLLING_529.csv',index=False)
    k.INPUTS.clear()


if __name__=='__main__':
    k.FINAL_APPROVED=True
    differences()
    k.five=rolling
    k.audit_final()
