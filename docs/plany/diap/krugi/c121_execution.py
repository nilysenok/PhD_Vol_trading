"""Forward C121 book. Each campaign is a single nonzero path."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from c110_spec import deadline
from c121_spec import DECISIONS, ACTIONS, MODES, LEDGER, strategy_for

STEP = pd.Timedelta(minutes=10)
DAY = pd.Timedelta(hours=18)


class Controller:
    def __init__(self,name,offset):
        self.strategy = strategy_for(name)
        self.kind = 'roll' if ':ROLL-' in name else 'base' if ':B0-' in name else name[-1]
        self.offset = offset
        self.active,self.pending,self.sold,self.quotes = {},{},{},{}
        self.mode = 'NORMAL'
        self.log,self.orders,self.switches,self.decisions = [],[],[],[]

    def close(self,t,b,i,at):
        if b.volume[i]>0:
            self.quotes[t] = at,b.close[i]
        if self.kind!='1' or t not in self.active:
            return
        c = self.active[t]
        if c.added or at>=c.cap:
            return
        gap = c.prev*np.log(b.open[i]/b.close[i-1]) if c.prev else 0.
        div = c.prev*.87*b.div[i]
        c.g += (gap+div)+c.x*np.log(b.close[i]/b.open[i])
        if b.volume[i]>0 and c.g-c.fee>=(2+self.offset)*.00025 and b.close[i]>=c.e.L_star:
            c.added,c.target = True,1.
            self.orders.append((t,c.e.source_id,at,'add'))

    def vote(self,at):
        m = len(self.active)
        red = self.mode=='RED'
        below = above = 0
        if not m:
            red = False
        elif m>=2:
            for t,c in self.active.items():
                if t not in self.quotes:
                    return
                stamp,price = self.quotes[t]
                if stamp.date()!=at.date() or at-stamp>2*STEP:
                    return
                below += int(price<c.e.L_star)
                above += int(price>c.e.L_star)
            if red:
                red = above<m
            else:
                red = 6*below>(3+self.offset)*m
        if red!=(self.mode=='RED'):
            self.mode = 'RED' if red else 'NORMAL'
            self.switches.append((at,self.mode,m,below,above))
            for c in self.active.values():
                c.target = .5 if red else 1.

    def source(self,e):
        t = e.ticker
        if e.signal_date.year<2015:
            reason = 'warmup'
        elif not e.admission_ready:
            reason = e.reason
        elif t in self.active or self.sold.get(t)==e.signal_date:
            reason = 'occupied'
        else:
            reason = 'selected'
            self.pending[t] = e
        self.decisions.append((t,e.source_id,e.bar,e.signal_time,reason,reason=='selected'))

    def clock(self,at):
        for t,e in list(self.pending.items()):
            if at>=e.signal_date+DAY:
                self.orders.append((t,e.source_id,e.signal_date+DAY,'expired'))
                del self.pending[t]
        if self.kind not in ('2','roll'):
            return
        for t,c in self.active.items():
            if at!=c.cap or c.renewed:
                continue
            stamp,price = self.quotes.get(t,(None,None))
            if self.kind=='roll' or (stamp==at and price>c.entry and price>c.e.L_star):
                c.renewed,c.cap,c.target = True,at.normalize()+DAY,.5+.25*self.offset
                self.orders.append((t,c.e.source_id,at,'renew'))

    def opening(self,t,b,i,at):
        if t in self.pending:
            e = self.pending.pop(t)
            goal = .5 if self.kind=='1' or self.mode=='RED' else 1.
            c = SimpleNamespace(e=e,entry=b.open[i],cap=deadline(at,self.strategy),
                x=0.,target=goal,fee=0.,g=0.,added=False,renewed=False)
            reason = 'entry'
        elif t in self.active:
            c = self.active[t]
            c.prev = c.x
            if at>=c.cap:
                c.target,reason = 0.,'exit'
            elif c.target==c.x:
                return
            elif self.kind=='3':
                reason = 'restore' if c.target>c.x else 'reduce'
            else:
                reason = 'add' if self.kind=='1' else 'renew'
        else:
            return
        if c.target>c.x and b.ban[i]:
            self.orders.append((t,c.e.source_id,at,'div'))
            c.target = c.x
            return
        cost = .0005*abs(c.target-c.x)
        self.log.append((t,c.e.source_id,int(i),at,c.x,c.target,cost,float(b.open[i]),reason))
        c.prev,c.x,c.fee = c.x,c.target,c.fee+cost
        if c.x:
            self.active[t] = c
        else:
            del self.active[t]
            self.sold[t] = at.normalize()

    def save(self,tables):
        for name,rows,cols in [('ledger',self.log,LEDGER),('actions',self.orders,ACTIONS),
                ('decisions',self.decisions,DECISIONS),('modes',self.switches,MODES)]:
            tables[name] = pd.DataFrame(rows,columns=cols)


def arrays(b):
    return SimpleNamespace(open=b.open.to_numpy(float),close=b.close.to_numpy(float),
        volume=b.volume.to_numpy(float),ban=b.zapret_div.to_numpy(bool),
        div=b['div'].to_numpy(float) if 'div' in b else np.zeros(len(b)))


def execute(bars,name,offset,tables,damage):
    engine = Controller(name,offset)
    events = {}
    for e in tables['events'].itertuples():
        events.setdefault(e.signal_time,[]).append(e)
    times = {t:pd.DatetimeIndex(b.vremya) for t,b in bars.items()}
    data = {t:arrays(b) for t,b in bars.items()}
    grid = pd.DatetimeIndex(np.unique(np.concatenate([t.values for t in times.values()])))
    clock = pd.date_range(grid.min().normalize(),grid.max().normalize()+pd.Timedelta(days=1))
    dates = grid.union(grid+STEP).union(clock+DAY).union(clock+pd.Timedelta(minutes=630 if engine.strategy=='S5' else 610))
    end = damage[0] if damage else grid.max()+STEP
    dates = dates[dates<=end]
    op = {t:g.get_indexer(dates) for t,g in times.items()}
    cl = {t:g.get_indexer(dates-STEP) for t,g in times.items()}
    closes = dates.isin(grid+STEP)
    for k,at in enumerate(dates):
        if damage and at==end and not damage[1]:
            break
        if closes[k] and at.year>=2015:
            for t in (data if engine.kind=='3' else engine.active):
                i = cl[t][k]
                if i>=0:
                    engine.close(t,data[t],i,at)
            if engine.kind=='3':
                engine.vote(at)
        engine.clock(at)
        for e in events.get(at,()):
            engine.source(e)
        if damage and at==end:
            break
        for t in sorted(engine.pending.keys()|engine.active.keys()):
            i = op[t][k]
            if i>=0:
                engine.opening(t,data[t],i,at)
    engine.save(tables)
    positions = {t:np.zeros(len(b)) for t,b in bars.items()}
    for t,_,i,_,old,x,*_ in engine.log:
        positions[t][i] = x-old
    return {t:x.cumsum() for t,x in positions.items()}
