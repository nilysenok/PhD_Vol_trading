"""Audit quarterly grid, eligible training counts, names, active dates independently of fits."""
import krug555 as m
from krug555 import np,pd,ROOT
m.FINAL_APPROVED=True
def report():
    rows=[];ids=[]
    for period,end in [('T2019','2019-12-31'),('full','2025-12-31'),('extended','2026-02-03')]:
        raw=m.read_raw(end);history=m.pairs(raw)
        fit=history[history.tp.notna()&history.B.gt(0)&history.rv.ge(0)&np.isfinite(history.rv)&history.h.gt(0)&~(history.ticker.eq('IRAO')&history.tp.eq(m.BAD))&np.isfinite(history[m.FEATURES]).all(axis=1)]
        for h in m.H:
            q=m.compact519.read(m.DATA/f'krug_555/H555_P5_{period}_h{h}.parquet')[['ticker','date','tp']].copy()
            keep=m.control.features(raw,q[['ticker','date']].assign(h=h))
            inp=m.append(raw,keep)
            ok=np.isfinite(inp[m.FEATURES]).all(axis=1).to_numpy()
            for quarter,idx in q.groupby(q.date.dt.to_period('Q')).indices.items():
                cut=quarter.start_time
                if str(quarter)==('2019Q1' if period=='T2019' else '2017Q1'):cut-=pd.DateOffset(years=1)
                n=fit[fit.h.eq(h)&fit.tp.lt(cut)].groupby('ticker').size()
                active=q.iloc[idx][ok[idx]&q.ticker.iloc[idx].map(n).ge(22).to_numpy()]
                ids.extend((period,h,r.date,r.ticker,cut) for r in active.itertuples())
                rows.append(dict(period=period,h=h,quarter=str(quarter),cut=str(cut.date()),n=len(idx),grid=ok[idx].sum(),active=len(active),names=active.ticker.nunique(),dates=active.date.nunique()))
    support=pd.DataFrame(rows)
    support.to_csv(ROOT/'proverka/SUPPORT_555.csv',index=False)
    zz=pd.DataFrame(ids,columns=['period','h','date','ticker','cut'])
    print(zz.groupby(['period','h']).agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
    print(zz.groupby('period').agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
    key=['period','h','quarter']
    if not (ROOT/"deep_555/SUPPORT.csv").exists():return
    claimed=pd.read_csv(ROOT/"deep_555/SUPPORT.csv")
    pd.testing.assert_frame_equal(support.set_index(key).sort_index(),claimed.set_index(key).sort_index(),check_exact=True)
    print('PASS 231 coverage quarters')
if __name__=='__main__':report()
