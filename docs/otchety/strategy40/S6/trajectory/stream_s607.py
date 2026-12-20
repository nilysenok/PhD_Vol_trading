"""S6-07 sparse clock for the sequential state machine. Decisions use the original bar indices."""
import numpy as np
import pandas as pd
from stream_s606 import simulate,weekday,STEP


class OpeningIndex:
    def __init__(self,frame):
        t=pd.DatetimeIndex(frame.vremya)
        if not len(t) or t.hasnans or not t.is_unique or not t.is_monotonic_increasing or t.tz:
            raise ValueError("clock")
        day=t.normalize()
        elapsed=t-day
        idx=np.flatnonzero(elapsed.isin(pd.to_timedelta([740,760,1060],unit="m")))
        nights=np.flatnonzero((elapsed>=110*STEP)&(elapsed<114*STEP))
        first=nights[~day[nights].duplicated()]
        due=day[elapsed==76*STEP]+104*STEP
        next_day=[weekday(d,1)+61*STEP for d in day[first]]
        sell=t.searchsorted(due.append(pd.DatetimeIndex(next_day)))
        self.kept=np.unique(np.r_[idx,first,sell[sell<len(t)]]).tolist()
        self.raw=frame[["vremya","open","zapret_div"]].iloc[self.kept].reset_index(drop=True)
