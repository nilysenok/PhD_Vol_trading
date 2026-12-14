"""C124 observations and exact comparisons on closed M10 bars."""
import hashlib
import json
from fractions import Fraction
from statistics import median
import pandas as pd

STEP = pd.Timedelta(minutes=10)


def minutes(n):
    return pd.Timedelta(minutes=n)


def probe(rows,ticker,time,kind,reason,**fields):
    rows.append((ticker,time,kind,reason,json.dumps(fields,sort_keys=True,
                 separators=(',',':'),allow_nan=False)))


class Observations:
    def __init__(self,contexts,damage):
        self.raw = {}
        self.std = {}
        self.damage = damage
        for ticker,ctx in contexts.items():
            for dest,table in ((self.raw,ctx['bars']),(self.std,ctx['standard'])):
                idx = pd.DatetimeIndex(table.vremya)
                if not idx.is_unique or not idx.is_monotonic_increasing:
                    raise ValueError('Invalid ordered observation times')
                dest[ticker] = (idx,table.close.to_numpy(),table.volume.to_numpy(),
                    table.open.to_numpy() if dest is self.raw else table.Wstd.to_numpy())

        self.horizon = max(b[0][-1] for b in self.raw.values() if len(b[0]))+STEP if not damage else damage[0]

    def visible(self,t):
        d = self.damage
        return t<=self.horizon and (not d or t<d[0] or (d[1] and t==d[0]))

    def observation(self,ticker,t,raw=False,opening=False):
        if not self.visible(t+STEP if opening else t):
            return None
        index,close,volume,extra = (self.raw if raw else self.std)[ticker]
        try:
            i = index.get_loc(t if opening else t-STEP)
        except KeyError:
            return None
        if volume[i]<=0:
            return None
        return float(extra[i] if opening else close[i])

    def peers(self,exclude,start,stop,raw=False):
        if raw and start+STEP>stop:
            return {}
        changes = {}
        for t in self.std:
            if t==exclude:
                continue
            x = self.observation(t,start,raw,raw)
            y = self.observation(t,stop,raw)
            if x is not None and y is not None:
                changes[t] = Fraction(y)/Fraction(x)
        return changes


def encoded(values):
    return {k:str(v) for k,v in values.items()}


def morning(o,t,day,points,group,offset,rows):
    for e,r in points:
        if r.direction!=-1 or not day+minutes(670)<=e<=day+minutes(780+offset*10):
            continue
        ix,_,_,means = o.std[t]
        w = float(means[ix.get_loc(e-STEP)])
        anchor = e-minutes(30)
        g = o.peers(t,anchor,e) if group else {}
        reason = ('anchor' if o.observation(t,anchor) is None else
                  'level' if not w>r.level else 'peers' if group and len(g)<8 else
                  'falling' if 2*sum(x<1 for x in g.values())>len(g) else 'fixed')
        probe(rows,t,e,'low',reason,D=float(r.level).hex(),
              W=None if pd.isna(w) else w.hex(),g=encoded(g))
        if reason!='fixed':
            continue
        anchor_price = Fraction(o.observation(t,e))
        now = e+STEP
        while now<=day+minutes(830):
            price = o.observation(t,now)
            if price is not None:
                g = o.peers(t,e,now) if group else {}
                own = Fraction(price)/anchor_price
                reason = ('price' if not r.level<price<w else 'peers' if group and len(g)<8
                          else 'lag' if group and own<=median(g.values()) else 'ready')
                probe(rows,t,now,'rebound',reason,own=str(own),g=encoded(g))
                if reason=='ready':
                    return now,w
            now += STEP
        break
    return None


def rotation(o,day,available,signals,points,neutral,offset,rows):
    a,b,c = (day+minutes(n) for n in (660,1010+10*offset,1070))
    u,h,p = {},set(),{}

    def report(reason,out='',add=''):
        probe(rows,'*',c,'rotation',reason,L=sorted(signals),U=sorted(u),H=sorted(h),
              P={t:list(map(str,pair)) for t,pair in p.items()},out=out,add=add)
        return out,add

    for t in sorted(available):
        x,y,z = [o.observation(t,s) for s in (a,b,c)]
        if None not in (x,y,z):
            u[t] = (Fraction(y)/Fraction(x),Fraction(z)/Fraction(x))
    if len(u)<9:
        return report('universe')
    for t in signals.intersection(u):
        vote = sum(Fraction(r.weight)*r.direction for e,r in points[t] if e<=b)
        if vote>0 and u[t][0]>1:
            h.add(t)
    if len(h)<2:
        return report('leaders')
    m,n = [median(u[t][i] for t in h) for i in (0,1)]
    if n<m:
        return report('retreat')
    for t,(early,late) in u.items():
        if t not in signals and early<m:
            p[t] = early/m,late/n
    if len(p)<2:
        return report('pool')
    recovery = {t:y-x for t,(x,y) in p.items() if x<y<1}
    if not recovery:
        return report('none')
    out = min(h,key=lambda t:(-u[t][1],t))
    if neutral:
        add = min(p,key=lambda t:(hashlib.sha256(f'{day.date()}|{t}'.encode()).digest(),t))
    else:
        add = min(recovery,key=lambda t:(-recovery[t],t))
    return report('swap',out,add)


def protection(o,t,entry,price,unconditional,offset,rows):
    at = entry.normalize()+minutes(1120+10*offset)
    if not o.visible(max(entry,at)):
        return None
    own,peers = None,{}
    if entry>=at:
        reason = 'late'
    else:
        close = o.observation(t,at,raw=True)
        if close is None:
            reason = 'missing'
        else:
            own = Fraction(close)/Fraction(price)
            peers = o.peers(t,entry,at,raw=True)
            reason = ('peers' if len(peers)<8 else 'sell' if unconditional or
                      (own<1 and own<median(peers.values())) else 'keep')
    probe(rows,t,max(entry,at),'protection',reason,own=None if own is None else str(own),
          g=encoded(peers))
    return at if reason=='sell' else None
