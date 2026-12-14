"""One physical slot per ticker, settled independently for every C124 policy."""
from collections import defaultdict
import numpy as np
import pandas as pd
from c110_spec import deadline
from c124_signals import Observations, morning, rotation, protection, minutes, STEP
from c124_spec import DECISIONS, ORDERS, LEDGER, PROBES, strategy_for, CENTRES


class Book:
    def __init__(self,contexts,name,horizon,offset,damage):
        self.data = Observations(contexts,damage)
        self.strategy = strategy_for(name)
        self.policy = name[-1] if name in CENTRES else name[5:-3]
        self.horizon,self.offset = horizon,offset
        self.bars = {t:c['bars'] for t,c in contexts.items()}
        self.position = {t:np.zeros(len(b)) for t,b in self.bars.items()}
        self.until = {}
        self.orders,self.decisions,self.ledger,self.probes = [],[],[],[]

    def available(self,t,day):
        return t not in self.until or self.until[t]<day

    def sell(self,t,entry,w):
        times,_,_,opens = self.data.raw[t]
        f = times[entry]
        day = f.normalize()
        if w is not None:
            at = day+minutes(1020)
            for i in range(entry,times.searchsorted(at)):
                now = times[i]+STEP
                if now>=at:
                    break
                observed = self.data.observation(t,now)
                if observed is not None and observed>=w:
                    j = times.searchsorted(now)
                    if j<len(times) and times[j]<at:
                        return j,'target'
                    break
            return times.searchsorted(at),'time'
        end = times.searchsorted(deadline(f,self.strategy))
        if self.policy in ('3','UNCOND'):
            at = protection(self.data,t,f,float(opens[entry]),self.policy=='UNCOND',
                            self.offset,self.probes)
            if at is not None:
                i = times.searchsorted(at)
                if i<end and times[i]<day+minutes(1140):
                    return i,'early_exit'
        return end,'cap'

    def request(self,t,at,route,w=None,replaced=False):
        day = at.normalize()
        reason = 'replaced' if replaced else 'selected' if self.available(t,day) else 'blocked'
        self.decisions.append((t,at,route,reason=='selected',reason))
        if reason!='selected':
            return
        times,_,_,opens = self.data.raw[t]
        left,right = (at,day+minutes(840)) if w is not None else (day+minutes(1100),day+minutes(1140))
        i = times.searchsorted(left)
        if i==len(times) or times[i]>=right:
            status = 'expired' if self.horizon>=right else 'pending'
            self.orders.append((t,at,route,status,-1))
            return
        b = self.bars[t]
        div = 'zapret_div' in b and bool(b.zapret_div.iat[i])
        self.orders.append((t,at,route,'div' if div else 'filled',i))
        if div:
            return
        self.ledger.append((t,at,route,i,times[i],1.,.0005,float(opens[i]),'entry'))
        j,why = self.sell(t,i,w)
        self.position[t][i:j] = 1.
        # Earlier dates are blocked by occupancy, the exit date by the sale.
        self.until[t] = times[j].normalize() if j<len(times) else pd.Timestamp.max
        if j<len(times):
            self.ledger.append((t,at,route,j,times[j],0.,.0005,float(opens[j]),why))

    def trade(self,day,points,night):
        if self.policy in ('1','EARLY','NOPEER'):
            for t,events in sorted(points.items()):
                signal = morning(self.data,t,day,events,self.policy!='NOPEER',self.offset,self.probes)
                if signal:
                    self.request(t,signal[0],'EARLY',w=signal[1])
        if self.policy=='EARLY' or not night:
            return
        at = day+minutes(1070)
        out,add = '',''
        if self.policy in ('2','NEUTRAL'):
            available = {t for t in self.bars if self.available(t,day)}
            if night & available:
                out,add = rotation(self.data,day,available,night & available,points,
                                   self.policy=='NEUTRAL',self.offset,self.probes)
        for t in sorted(night):
            self.request(t,at,'NIGHT',replaced=t==out)
        if add:
            self.request(add,at,'SWAP')


def execute(contexts,name,tables,horizon,offset,damage):
    book = Book(contexts,name,horizon,offset,damage)
    by_day = defaultdict(lambda:defaultdict(list))
    signals = defaultdict(set)
    for r in tables['crossings'].itertuples():
        if r.qualified:
            t = book.data.raw[r.ticker][0][r.bar]+STEP
            by_day[t.normalize()][r.ticker].append((t,r))
    for e in tables['events'].itertuples():
        signals[e.signal_date].add(e.ticker)
    try:
        for day in sorted(set(by_day)|set(signals)):
            if day.year>=2015:
                book.trade(day,by_day[day],signals[day])
    finally:
        tables['decisions'] = pd.DataFrame(book.decisions,columns=DECISIONS).astype({'selected':bool})
        tables['orders'] = pd.DataFrame(book.orders,columns=ORDERS)
        tables['ledger'] = pd.DataFrame(book.ledger,columns=LEDGER)
        tables['probes'] = pd.DataFrame(book.probes,columns=PROBES)
    return book.position
