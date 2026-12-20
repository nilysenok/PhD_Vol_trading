"""Entry-only restriction. Retain the accounting and filling engines from 70."""
from unittest.mock import patch
import numpy as np
import author70
import peer70


def model(live,allow,prices):
    # Most recent buy after most recent break. Used for diagnostic close/next only.
    row = np.arange(len(live))[:,None]+1
    enter = live & allow & np.isfinite(prices)
    return np.maximum.accumulate(enter*row,axis=0)>np.maximum.accumulate(~live*row,axis=0)


def restrict(allow):
    base = author70._Queue
    other = peer70.PositionQueue

    class Checked(base):
        def close(self,idx,valid,state,right,entry,exit_,orders):
            super().close(idx,valid,state,right,entry,exit_,orders)
            stop = (orders>0)&~allow[idx]
            self.buy_at[stop] = -1
            orders[stop] = 0

    class Alternative(other):
        def observe_close(self,time,overnight):
            price = self.open[time].copy()
            mask = ~allow[time] & self.state[time] & ~self.position & self.right[time]
            if not mask.any():
                return super().observe_close(time,overnight)
            # Do not mask an opening. Hide a possible buy only during its decision.
            self.open[time,mask] = np.nan
            try:
                super().observe_close(time,overnight)
            finally:
                self.open[time] = price

    return patch.object(author70,'_Queue',Checked),patch.object(peer70,'PositionQueue',Alternative)
