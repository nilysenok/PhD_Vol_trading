"""C113 per-strategy chronological request cache and isolated B0 teacher."""
from datetime import datetime
import json

import pandas as pd

from c107_teacher import unit_excess
from c110_source import event_features
from c113_models import fit, score
from c113_support import support

BG = ['id','ticker','start','entry','exit','end','c','z','Y','W','A','x0','x1','x2','x3']
DAYS = ['id','day','net','eksp','rf_cost','excess']
PRED = ['ticker','source_id','bar','at','c','cutoff','mean','ratio','admitted','intent']


def cell(strategy, start, x):
    minute = start.hour*60 + start.minute
    late = minute >= (865 if strategy == 'S5' else 840)
    return (int(x[1] >= 4), int(x[0] >= .5), int(late), int(start.weekday() == 4))


def bits(c):
    return ''.join(map(str, c))


class Training:
    def __init__(self, market, contexts, generated, name):
        self.owner, self.strategy = name, name[5:7]
        self.contexts, self.market = contexts, market
        self.native = {t:set(v['events'].signal_start) for t,v in generated.items()}
        self.index = {t:pd.DatetimeIndex(ctx['standard'].vremya) for t,ctx in contexts.items()}
        self.times = {t:pd.DatetimeIndex(ctx['bars'].vremya) for t,ctx in contexts.items()}
        self.snapshots, self.examples, self.scores = {}, {}, {}
        self.background, self.days, self.counts = [], [], []
        self.failure = None
        self.predictions = {}

    def add(self, selected):
        ticker, start, entry, exit_time, end = selected
        key = ticker+'|'+start
        if key in self.examples:
            return
        ctx = self.contexts[ticker]
        signal = pd.Timestamp(start)
        row = ctx['standard'].iloc[self.index[ticker].get_loc(signal)]
        _, x = event_features(row, self.strategy)
        c, z = cell(self.strategy,signal,x), int(signal in self.native[ticker])
        clock = self.times[ticker]
        label = unit_excess(ctx['bars'], self.market['dni'], self.market['stavka'],
            clock.get_loc(pd.Timestamp(entry)),clock.get_loc(pd.Timestamp(exit_time)), campaign_id=key)
        if label['label_end'].isoformat() != end:
            raise ValueError('Teacher endpoint changed')
        days = label['days']
        active = days.eksp > 0
        y,w,a = int(label['ticks']),int((active & (days.net > 0)).sum()),int(active.sum())
        self.examples[key] = dict(ticker=ticker,start=datetime.fromisoformat(start),
            end=datetime.fromisoformat(end), c=c,z=z,Y=y,W=w,A=a)
        self.background.append([key,*selected,bits(c),z,str(y),str(w),str(a),*x])
        for r in days.itertuples():
            self.days.append([key,r.den.isoformat(),r.net,r.eksp,r.rf_cost,r.excess])

    def request(self, cutoff):
        if self.failure is not None:
            raise RuntimeError('Terminal C113 request error') from self.failure
        if cutoff not in self.snapshots:
            try:
                result = support(self.market['bary'],self.strategy,pd.Timestamp(cutoff))
                for selected in result['selected']:
                    self.add(selected)
                model = fit(self.examples.values(),self.strategy,cutoff)
                if model['N'] != result['N'] or model['status'] != result['status']:
                    raise ValueError('Inconsistent BG inventory')
                self.snapshots[cutoff] = model
                self.counts.append(result['counts'])
            except BaseException as error:
                self.failure = error
                raise
        return self.snapshots[cutoff]

    def predict(self, event, mechanism):
        at = pd.Timestamp(event.signal_time)
        result = [event.ticker,event.source_id,int(event.bar),at.isoformat()]
        if at.year < 2015 or not event.admission_ready:
            return result+['','','','',False,False]
        c = cell(self.strategy,event.signal_start,(event.x0,event.x1))
        model = self.request(datetime(at.year,1,1))
        if model['status']=='COLD' and at.month >= 7:
            model = self.request(datetime(at.year,7,1))
        key = model['cutoff'],c,mechanism
        if key not in self.scores:
            self.scores[key] = score(model,c,mechanism)
        m,r,allowed = self.scores[key]
        return result+[bits(c),model['cutoff'],str(m) if m is not None else '',
                       str(r) if r is not None else '',allowed,False]

    def tables(self):
        snapshots = [[s['cutoff'],json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False)]
                     for s in self.snapshots.values()]
        return dict(background=pd.DataFrame(self.background,columns=BG),
            bg_days=pd.DataFrame(self.days,columns=DAYS),
            snapshots=pd.DataFrame(snapshots,columns=['cutoff','payload']))
