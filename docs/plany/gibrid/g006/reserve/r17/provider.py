"""Authorized S01/cache adapter; never constructed by synthetic model tests."""
from model import NAMES
from axis import Axis
from engine import bounds,all_blocks
import reader


class Historical:
    def __init__(self,lock):self.lock=lock;self.cache={}

    def verify(self,branch):
        reader.require(branch)
        if reader.verify_normalized(branch,self.lock)!=17:raise ValueError('source panel mismatch')
        self.cache[branch]=reader.load_prices(branch,self.lock)
        # Dates only: no RV object for a future block enters the estimator.
        frame=reader.source(branch,dates_only=True)
        self.days=sorted(frame.date.dt.strftime('%Y-%m-%d').unique())
        if set(self.cache[branch])!=set(all_blocks(branch)):raise ValueError('source block keys')

    def verify_targets(self,branch):
        if reader.verify_normalized(branch,self.lock)!=17:raise ValueError('target source integrity')

    def prices(self,branch,block):
        start,stop=bounds(block)
        dates=[s for s in self.days if start<=s<stop]
        arrays=self.cache[branch][block]
        if any(a.shape!=(len(dates),17) for a in arrays.values()):raise ValueError('source date/column shape')
        return dates,arrays

    def axis(self,branch,before):
        frame=reader.source(branch,before=before)
        rows=(dict(ticker=r.ticker,date=r.date.strftime('%Y-%m-%d'),rv=float(r.rv)) for r in frame.itertuples())
        return Axis(rows)
