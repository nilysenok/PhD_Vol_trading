"""Three closed-bar events with no first-breakout requirement."""
import json
from fractions import Fraction
import pandas as pd
from c114_votes import EVENTS

EVENING = 'ticker day end_bar reason stats admitted'.split()


def recovery(slots,offset):
    up,down,first = [],[],-1
    for s in range(660,1070,10):
        p,r = slots.get(s-10),slots.get(s)
        if p is None or r is None or min(p.volume,r.volume)<=0:
            continue
        if r.open<p.close<=r.close:
            up.append(r.bar)
        if r.open>p.close>=r.close:
            down.append(r.bar)
        if first<0 and len(up)>=3+offset and len(up)>len(down):
            first = r.bar
    return dict(R=up,G=down,first=first),first>=0 and len(up)>len(down),''


def ranking(ticker,quotes,slots,offset):
    if ticker not in quotes:
        return {},False,'incomplete'
    j = sorted(set(quotes)-{ticker})
    a,b = [sum(quotes[t][i]<quotes[ticker][i] for t in j) for i in (0,1)]
    n = len(j)
    return dict(J=j,a=a,b=b,mid=slots[770].bar),4*a<=n and 8*b>(4+offset)*n,'support' if n<8 else ''


def excursions(slots,anchor,offset):
    pairs = []
    data = dict(L=float(anchor).hex(),pairs=pairs)
    start = None
    for s in range(660,1070,10):
        r = slots.get(s)
        if r is None or r.volume<=0:
            return data,False,'broken'
        if start is None:
            if not (slots[s-10].close>=anchor>r.close):
                continue
            start,low,volume = s,r.close,Fraction()
        low = min(low,r.close)
        volume += Fraction(float(r.volume))
        if r.close>=anchor:
            pairs.append([slots[start].bar,r.bar,float(low).hex(),str(volume),(s-start)//10])
            start = None
            if len(pairs)==2:
                p,q = pairs
                ok = low>float.fromhex(p[2]) and 4*volume<(4+offset)*Fraction(p[3]) and q[4]<=p[4]
                return data,ok,''
    return data,False,''


def anchors(contexts):
    result = {}
    for ticker,ctx in contexts.items():
        b = ctx['standard']
        usable = b.minute.isin([650,770,1060])&(b.volume>0)&(b.vremya==b.vremya.dt.floor('10min'))
        triples = b[usable].pivot(index='den',columns='minute',values='close')
        for d,x,y,z in triples.reindex(columns=[650,770,1060]).dropna().itertuples(name=None):
            result.setdefault(d,{})[ticker] = (Fraction(y)/Fraction(x),Fraction(z)/Fraction(x))
    return result


def outcome(ticker,slots,day,quotes,name,offset):
    a,z = slots.get(650),slots.get(1060)
    if a is None or z is None:
        return 'missing','',None
    if min(a.volume,z.volume)<=0:
        return 'zero','',None
    if not (a.source_ready and z.source_ready and day.A20>0 and day.Q0>0):
        return 'cold','',None
    def level(r):
        return r.R3 if name[5:7]=='S5' else r.Wstd+.6*r.A14
    limit = level(z)
    guard = z.close>limit if name[5:7]=='S5' else z.close>=limit
    if name[-1]=='1':
        stats,ok,why = recovery(slots,offset)
    elif name[-1]=='2':
        stats,ok,why = ranking(ticker,quotes,slots,offset)
    else:
        stats,ok,why = excursions(slots,level(a),offset)
        guard = guard and z.close>=level(a)
    reason = why or ('rejected' if not ok else 'accepted' if guard else 'guard')
    return reason,json.dumps(stats,sort_keys=True,separators=(',',':')) if stats else '',limit


def evaluate(contexts,name,offset,damage):
    quotes = anchors(contexts) if name[-1]=='2' else {}
    strategy = name[5:7]
    rows,events = [],[]
    for ticker,ctx in sorted(contexts.items()):
        b = ctx['standard']
        use = b.minute.between(650,1060)&(b.vremya==b.vremya.dt.floor('10min'))
        columns = 'bar den minute volume open close R3 Wstd A14 source_ready vremya'.split()
        groups = {}
        for r in b.loc[use,columns].itertuples():
            groups.setdefault(r.den,{})[r.minute]=r
        for day in ctx['source_days'].index:
            at = day+pd.Timedelta(minutes=1070)
            if damage and (at>damage[0] or (at==damage[0] and not damage[1])):
                continue
            slots = groups.get(day,{})
            common = ctx['days'].loc[day]
            why,stats,limit = outcome(ticker,slots,common,quotes.get(day,{}),name,offset)
            end = slots.get(1060)
            rows.append((ticker,day,-1 if end is None else end.bar,why,stats,why=='accepted'))
            if why=='accepted':
                sid = f'C119|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}'
                events.append((ticker,sid,strategy,end.bar,end.vremya,at,day,True,common.Q0,limit,'ready'))
    return dict(evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENTS))
