"""Rebuild states before s from raw earlier bars, separate from feature table truncation."""
import krug582 as m
import pandas as pd
import numpy as np
m.EARLY_APPROVED=True
def run():
  for year in (2016,2018):
    raw=m.read_raw(f'{year}-12-31')
    p=m.pairs(raw)
    valid=p.loc[p.date.dt.year.eq(year)&p.tp.dt.year.eq(year)&p.B.gt(0)&p.rv.ge(0)]
    dates={raw.date.max()}
    for h,t in valid.groupby('h'):
        dates.update((t.date.min(),t.date.max()))
    for s in sorted(dates):
        trimmed=raw[raw.date<s].copy()
        axes={t:pd.DatetimeIndex(trimmed.loc[trimmed.ticker.eq(t),'date']) for t in m.TICKERS}
        # Only the last personal u dates are needed by any of the 17 queries.
        us=pd.DatetimeIndex(sorted(set(a.max() for a in axes.values())))
        bars=np.stack([m.old.price_grid(f[f.timestamp<s].copy(),us) for _,f in (m.old.PAST_BARS[t] for t in m.TICKERS)],axis=2)
        cube=m.old.stock_features(bars)
        state={t:pd.DataFrame(cube[:,i],index=us,columns=m.FIELDS).reindex(axes[t]) for i,t in enumerate(m.TICKERS)}
        obs=m.hypothetical(trimmed,state,[s]);ref=m.hypothetical(raw,m.STATES[id(raw)],[s])
        pd.testing.assert_frame_equal(obs,ref,check_exact=True)
        for t,tab in trimmed.groupby('ticker'):
            assert tab.date.max()==obs.loc[obs.ticker.eq(t),'feature_source'].item()<s
        print('PASS raw date and bar removal before s',s.date(),len(obs),'queries',flush=True)
if __name__=='__main__':run()
