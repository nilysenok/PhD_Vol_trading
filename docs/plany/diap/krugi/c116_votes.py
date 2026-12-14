"""C116 current/previous volume ratio, exact integer cross-products."""
import numpy as np
import pandas as pd
from c114_votes import EVENTS

VOTES = 'ticker bar complete ready floor peers slower faster n a b hit first'.split()


def scan(ctx,strategy):
    native = ctx['standard']
    end = 1070 if strategy=='S5' else 1020
    return native[native['cross_'+strategy] & (native.vremya.dt.floor('10min')==native.vremya)
                  & (native.minute>=660) & (native.minute<end)]


def packs(raw,times,k):
    grid = pd.DatetimeIndex(raw.vremya)
    v = raw.volume.to_numpy(float)
    obs = np.array([grid.get_indexer(times-pd.Timedelta(minutes=10*d)) for d in range(k+1)])
    out = {}
    if len(grid):
        ok = (obs>=0).all(axis=0)&(v[obs]>0).all(axis=0)
        for j in np.flatnonzero(ok):
            pairs = [float(x).as_integer_ratio() for x in v[obs[:,j]]]
            scale = max(b for a,b in pairs)
            current,*prior = [a*(scale//b) for a,b in pairs]
            out[times[j]] = k*current,sum(prior)
    return out


def evaluate(books,own,time):
    ratio = books[own].get(time)
    peers = slower = faster = n = a = b = 0
    for j,book in enumerate(books):
        if j==own or time not in book:
            continue
        num,den = book[time]
        peers |= 1<<j
        n += 1
        if num>den:
            faster |= 1<<j
            b += 1
        if ratio and num*ratio[1]<den*ratio[0]:
            slower |= 1<<j
            a += 1
    above = ratio is not None and ratio[0]>ratio[1]
    tests = (4*a>=3*n,above and 2*b>n,not above and 2*b>n)
    return (ratio is not None,peers,slower,faster,n,a,b),tests


def vote(contexts,name,k):
    strategy = name[5:7]
    streams = {t:scan(ctx,strategy) for t,ctx in contexts.items()}
    stamps = pd.DatetimeIndex(sorted(set().union(*(set(f.vremya) for f in streams.values()))))
    books = [packs(ctx['bars'],stamps,k) for ctx in contexts.values()]
    votes,events = [],[]
    for i,(ticker,stream) in enumerate(streams.items()):
        used = set()
        days = contexts[ticker]['days'].reindex(stream.den)
        for r,day in zip(stream.itertuples(),days.itertuples()):
            ballot,tests = evaluate(books,i,r.vremya)
            full,*masks = ballot
            ready = bool(r.source_ready and day.A20>0 and day.Q0>0)
            floor = bool(np.isfinite(r.Vbar20) and r.volume>=r.Vbar20)
            hit = full and ready and floor and ballot[4]>=8 and tests[int(name[-1])-1]
            first = hit and r.den not in used
            votes.append((ticker,r.bar,full,ready,floor,*masks,hit,first))
            if first:
                used.add(r.den)
                sid = f'C116|{strategy}|{ticker}|{r.decision_time.isoformat()}|{name}|{k}'
                level = r.R3 if strategy=='S5' else r.Wstd+.6*r.A14
                events.append((ticker,sid,strategy,r.bar,r.vremya,r.decision_time,r.den,True,day.Q0,level,'ready'))
    return dict(votes=pd.DataFrame(votes,columns=VOTES),events=pd.DataFrame(events,columns=EVENTS))
