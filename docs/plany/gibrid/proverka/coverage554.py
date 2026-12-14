"""Independent date support, fixed permitted prefixes only. No replacement forecasts."""
import krug554 as m
from krug554 import pd,np

def run(end):
    raw=m.read_raw(end)
    pool=m.PROFILE[id(raw)]
    slots={f'{minute//60:02d}:{minute%60:02d}:00' for minute in range(600,1101,10)}
    union=None
    for t in m.TICKERS:
        file=m.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=m.audit.read(file,['timestamp','open','close'],end)
        accepted=rows.timestamp.dt.strftime('%H:%M:%S').isin(slots)&rows.close.gt(0)&np.isfinite(rows.close)
        times=rows.timestamp[accepted]
        counts=times.groupby(times.dt.normalize()).size()
        days=set(counts.index[counts==51])
        print(end,t,len(days))
        union=days if union is None else union&days
    idx=m.read_rvi(end)
    print(end,'17 full stock dates',len(union))
    for t,(axis,v) in pool.items():
        joint=[k for k in range(1,len(axis)) if axis[k] in union and axis[k]!=m.BAD and axis[k] in idx.index and axis[k-1] in idx.index]
        complete=np.flatnonzero(np.isfinite(v).all(axis=1))
        assert set(complete)<=set(joint)
        print(end,t,'paired grids',len(joint),'positive profiles',len(complete))
    print(end,'PASS original profile mask subset of explicit date intersection')
if __name__=='__main__':
    m.EARLY_APPROVED=True
    for end in ('2016-12-31','2018-12-31'):run(end)
    import sys
    if '--final-approved' in sys.argv:
        m.EARLY_APPROVED=False;m.FINAL_APPROVED=True
        for end in ('2019-12-31','2025-12-31','2026-02-03'):run(end)
