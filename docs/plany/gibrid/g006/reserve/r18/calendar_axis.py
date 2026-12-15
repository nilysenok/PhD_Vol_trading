"""Personal session clocks and K617 causal readiness, no file access."""
from bisect import bisect_left
from math import isfinite
from datetime import date
from constants import NAMES,quarter

BREAK='2015-01-20'


def periods_before(cut):
    year,q=2014,4
    while True:
        start=f'{year}-{3*q-2:02d}-01'
        if q==4:stop=f'{year+1}-01-01'
        else:stop=f'{year}-{3*q+1:02d}-01'
        if stop>cut:break
        yield start,stop
        q+=1
        if q==5:year+=1;q=1


class Axis:
    def __init__(self,rows):
        self.data={name:[] for name in NAMES};self._initialized={}
        for r in rows:
            if r['ticker'] not in self.data:raise ValueError('outside panel')
            date.fromisoformat(r['date'])
            if not('2014-01-01'<=r['date']<='2018-12-31'):raise ValueError('outside early dates')
            self.data[r['ticker']].append((r['date'],float(r['rv'])))
        for name,values in self.data.items():
            values.sort()
            if len({s for s,y in values})!=len(values):raise ValueError('duplicate personal date')
        self.days={name:[s for s,y in values] for name,values in self.data.items()}
        self.bydate={name:dict(values) for name,values in self.data.items()}
        self.union=sorted({s for values in self.data.values() for s,y in values})

    def prefix(self,cut):
        return Axis(dict(ticker=name,date=s,rv=y) for name,values in self.data.items()
                    for s,y in values if s<cut)

    def queries(self,start,stop):
        return [s for s in self.union if start<=s<stop]

    def last(self,name,s):
        j=bisect_left(self.days[name],s)-1
        return self.data[name][j] if j>=0 else None

    def initialized(self,cut):
        if cut in self._initialized:return self._initialized[cut]
        value=all(sum(s<cut and isfinite(y) and y>0 and
                       not(name=='IRAO' and s==BREAK) for s,y in values)>=22
                   for name,values in self.data.items())
        self._initialized[cut]=value
        return value

    def geometry(self,s,cut):
        if not self.initialized(cut):return False
        past=[self.last(name,s) for name in NAMES]
        if any(x is None for x in past):return False
        if len({x[0] for x in past})!=1:return False
        u=past[0][0]
        return u>=cut and u!=BREAK and all(isfinite(x[1]) and x[1]>0 for x in past)

    def label(self,name,s,start,stop,h=22):
        if h!=22:raise ValueError('R18 labels only h22')
        dates=self.days[name]
        j=bisect_left(dates,s)
        if j==len(dates) or dates[j]!=s:
            return dict(real=False,tp='',Y=None,status='no_s')
        if j+h>=len(dates):return dict(real=True,tp='',Y=None,status='unknown')
        tp=dates[j+h]
        if not start<=tp<stop:return dict(real=True,tp=tp,Y=None,status='outside')
        y=self.data[name][j+h][1]
        if not isfinite(y) or y<0:return dict(real=True,tp=tp,Y=None,status='invalid')
        return dict(real=True,tp=tp,Y=y,status='ok' if y>0 else 'zero')

    def component_counts(self,cut):
        direct=transitions=0
        for start,stop in periods_before(cut):
            # This copy physically has no observations at/after the closed quarter.
            past=self.prefix(stop)
            for s in past.queries(start,stop):
                if not past.geometry(s,start):continue
                if any((v:=past.label(name,s,start,stop))['Y'] is not None and
                       not(name=='IRAO' and v['tp']==BREAK) for name in NAMES):
                    direct+=1
                complete=[past.bydate[name].get(s) for name in NAMES]
                if s!=BREAK and all(y is not None and isfinite(y) and y>0 for y in complete):
                    transitions+=1
        return direct,transitions

    def ready(self,s,cut,counts=None):
        # Never tests presence/RV on s. Only the completed prefix and frozen counts.
        direct,transitions=counts if counts is not None else self.prefix(cut).component_counts(cut)
        return min(direct,transitions)>=22 and self.geometry(s,cut)
