"""Synthetic-only common coverage and already-open phases for integration38/39."""
from functools import lru_cache
import numpy as np
import pandas as pd
import cel_dannye as D
import cel_dannye3 as D3
import chest_lib as CL

@lru_cache(maxsize=1)
def frame():
    dates=pd.bdate_range('2019-01-02','2026-02-03')
    c=100*np.exp(.002*np.arange(len(dates)))
    c[(dates>='2021-06-01')&(dates<='2021-06-30')]*=.5  # causal reset before measured periods
    h=pd.concat([pd.DataFrame(dict(ticker=t,datetime=dates+pd.Timedelta(hours=10+hour),
              open=c,high=c*1.001,low=c*.999,close=c,volume=1.))
              for t in D.TICKERS for hour in range(9)],ignore_index=True)
    return h,pd.Series(c,index=dates)

def integration_gate_market(mode):
    assert mode=='vorota' and D.last_day(mode)==pd.Timestamp('2026-02-03')
    h,idx=frame()
    return D3.build_market3(h,idx,mode,D.last_day(mode),pd.Series(.08,index=pd.date_range('2018-01-01','2026-02-03')))

def actual_performance_rate():
    # Same unpatched historical curve as CEL.cmd_check, supplied before fake opening.
    return CL.kr_diss()
